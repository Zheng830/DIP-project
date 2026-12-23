import cv2
import numpy as np


# ==========================================
# IMAGE SEGMENTATION
# ==========================================

# Grayscale Conversion
def convert_to_grayscale(image):

    # Check whether image is already grayscale
    if image.ndim == 2:
        return image.copy()

    # Convert BGR image to grayscale
    grayscale_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return grayscale_image

# Sobel Edge Detection
def sobel_edge_detection(image, ksize=3):

    grayscale_image = convert_to_grayscale(image)

    # Calculate gradient in X direction
    sobel_x = cv2.Sobel(
        grayscale_image,
        cv2.CV_64F,
        1,
        0,
        ksize=ksize
    )

    # Calculate gradient in Y direction
    sobel_y = cv2.Sobel(
        grayscale_image,
        cv2.CV_64F,
        0,
        1,
        ksize=ksize
    )

    # Calculate gradient magnitude
    gradient_magnitude = np.sqrt(
        sobel_x ** 2 + sobel_y ** 2
    )

    # Convert gradients into displayable images
    sobel_x_image = cv2.convertScaleAbs(sobel_x)

    sobel_y_image = cv2.convertScaleAbs(sobel_y)

    magnitude_image = cv2.normalize(
        gradient_magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    return sobel_x_image, sobel_y_image, magnitude_image

# Canny Edge Detection
def canny_edge_detection(
    image,
    low_threshold=50,
    high_threshold=150
):

    # Convert image to grayscale
    grayscale_image = convert_to_grayscale(image)

    # Apply Canny Edge Detection
    canny_result = cv2.Canny(
        grayscale_image,
        low_threshold,
        high_threshold
    )

    return canny_result

# Morphological Closing
def morphological_closing(
    binary_image,
    kernel_width=25,
    kernel_height=15,
    iterations=1
):

    # Create rectangular structuring element
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, kernel_height)
    )

    # Apply morphological closing
    closing_result = cv2.morphologyEx(
        binary_image,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=iterations
    )

    return closing_result
# Contour Detection
def detect_contours(binary_image):

    contours, hierarchy = cv2.findContours(
        binary_image.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours

# Geometric Filtering
def filter_plate_candidates(
    contours,
    image_shape,
    min_area_ratio=0.0004,
    max_area_ratio=0.05,
    min_aspect_ratio=1.5,
    max_aspect_ratio=7.0,
    max_angle=45
):

    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width

    candidates = []

    for contour in contours:

        # Minimum rotated bounding rectangle
        rect = cv2.minAreaRect(contour)

        center, (width, height), angle = rect

        # Prevent division by zero
        if width <= 0 or height <= 0:
            continue

        # Calculate rectangle area ratio
        area = width * height
        area_ratio = area / image_area

        if not (
            min_area_ratio <= area_ratio
            <= max_area_ratio
        ):
            continue

        # Calculate aspect ratio
        long_side = max(width, height)
        short_side = min(width, height)

        aspect_ratio = long_side / short_side

        if not (
            min_aspect_ratio <= aspect_ratio
            <= max_aspect_ratio
        ):
            continue

        # Calculate long-side orientation
        if width < height:
            angle = angle + 90

        angle = (angle + 90) % 180 - 90

        if abs(angle) > max_angle:
            continue

        # Convert rectangle into four corner points
        box = cv2.boxPoints(rect)
        box = box.astype(np.int32)

        # Store valid candidate
        candidates.append({
            "contour": contour,
            "rect": rect,
            "box": box,
            "area_ratio": area_ratio,
            "aspect_ratio": aspect_ratio,
            "angle": angle
        })

    return candidates

# Candidate Region Cropping and Rotation Correction
def crop_plate_candidate(image, candidate):

    # Obtain rotated rectangle properties
    center, (width, height), _ = candidate["rect"]

    long_side = max(width, height)
    short_side = min(width, height)

    angle = candidate["angle"]

    # Create rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # Rotate image
    image_height, image_width = image.shape[:2]

    rotated_image = cv2.warpAffine(
        image,
        rotation_matrix,
        (image_width, image_height)
    )

    # Crop candidate region
    cropped_candidate = cv2.getRectSubPix(
        rotated_image,
        (
            max(1, int(round(long_side))),
            max(1, int(round(short_side)))
        ),
        center
    )

    return cropped_candidate

# Global Thresholding
def global_thresholding(image, threshold=128):

    # Convert input image to grayscale
    grayscale_image = convert_to_grayscale(image)

    # Apply global thresholding
    threshold_value, binary_image = cv2.threshold(
        grayscale_image,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary_image

# Otsu Thresholding
def otsu_thresholding(image):

    # Convert input image to grayscale
    grayscale_image = convert_to_grayscale(image)

    # Apply Otsu Thresholding
    optimal_threshold, binary_image = cv2.threshold(
        grayscale_image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return optimal_threshold, binary_image

# Adaptive Thresholding
def adaptive_thresholding(
    image,
    block_size=31,
    c_value=5
):

    # Convert input image to grayscale
    grayscale_image = convert_to_grayscale(image)

    # Apply Adaptive Thresholding
    binary_image = cv2.adaptiveThreshold(
        grayscale_image,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_value
    )

    return binary_image

# ==========================================
# CHARACTER-LIKE REGION DETECTION
# ==========================================

SEGMENTATION_MODES = ("standard", "relaxed", "grouping", "split")
SPLIT_RADIUS_RATIOS = (0.04, 0.07, 0.10, 0.13)


def _overlaps(a, b):
    return (
        a["x"] < b["x"] + b["width"] and b["x"] < a["x"] + a["width"]
        and a["y"] < b["y"] + b["height"] and b["y"] < a["y"] + a["height"]
    )


def _group_fragments(accepted, stats, labels):
    """Pair rejected labels using the existing aligned row as a reference."""
    aligned = analyze_character_alignment(accepted)
    if not aligned:
        return accepted, labels

    height = np.median([r["height"] for r in aligned])
    width = np.median([r["width"] for r in aligned])
    xs = [r["x"] + r["width"] / 2 for r in aligned]
    bottoms = [r["y"] + r["height"] for r in aligned]
    if max(xs) == min(xs):
        return accepted, labels
    slope, intercept = np.polyfit(xs, bottoms, 1)
    used = {r["label"] for r in accepted}
    fragments = []
    for label in range(1, len(stats)):
        if label in used:
            continue
        x, y, w, h, area = map(int, stats[label])
        if w <= 1.50 * width and h <= 1.25 * height:
            fragments.append((x, y, w, h, area, label))

    # Compare only horizontally intersecting boxes, in deterministic order.
    fragments.sort()
    pairs = []
    for i, (x, y, w, h, area, first) in enumerate(fragments):
        for j in range(i + 1, len(fragments)):
            u, v, a, b, mass, second = fragments[j]
            if u >= x + w:
                break
            overlap = min(x + w, u + a) - u
            gap = max(0, v - (y + h), y - (v + b))
            if overlap < 0.5 * min(w, a) or gap > 0.25 * height:
                continue

            top, bottom = min(y, v), max(y + h, v + b)
            new_h = bottom - top
            new_w = max(x + w, u + a) - x
            if not 0.75 * height <= new_h <= 1.25 * height or new_w > 1.5 * width:
                continue
            aspect = new_w / new_h
            fill = (area + mass) / (new_h * new_w)
            if not 0.08 <= aspect <= 1.10 or not 0.12 <= fill <= 0.90:
                continue
            error = abs(bottom - (slope * (x + new_w / 2) + intercept))
            if error > 0.35 * height:
                continue
            region = dict(
                label=first, component_labels=(first, second),
                x=x, y=top, width=new_w, height=new_h, area=area + mass,
                height_ratio=new_h / labels.shape[0], aspect_ratio=aspect, fill_ratio=fill
            )
            pairs.append((error, abs(new_h - height), gap, first, second, region))

    # Relabel existing foreground only. Never draw a bridge across the gap.
    grouped = list(accepted)
    output = labels
    for _, _, _, first, second, region in sorted(pairs):
        if first in used or second in used or any(_overlaps(region, r) for r in grouped):
            continue
        if output is labels:
            output = labels.copy()
        x, y, w, h, _ = stats[second]
        patch = output[y:y+h, x:x+w]
        patch[patch == second] = first
        used.update((first, second))
        grouped.append(region)
    return sorted(grouped, key=lambda r: r["x"]), output


def _split_wide_components(accepted, stats, labels, radius_ratio):
    """Partition only wide rejects. Erosion locates cores, never output pixels."""
    rows, cols = labels.shape
    output = labels
    regions = list(accepted)
    next_label = len(stats)
    for label in range(1, len(stats)):
        x, y, w, h, _ = map(int, stats[label])
        if w <= 1.10 * h or not 0.18 <= h / rows <= 0.75:
            continue
        if x == 0 or y == 0 or x + w >= cols or y + h >= rows:
            continue

        foreground = labels[y:y+h, x:x+w] == label
        radius = max(1, round(radius_ratio * h))
        size = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        eroded = cv2.erode(foreground.astype(np.uint8), kernel,
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        count, cores, core_stats, _ = cv2.connectedComponentsWithStats(eroded)
        # Short stroke remnants are not independent character cores.
        ids = [i for i in range(1, count) if core_stats[i, cv2.CC_STAT_HEIGHT] >= 0.50 * h]
        if len(ids) < 2:
            continue
        ids.sort(key=lambda i: core_stats[i, cv2.CC_STAT_LEFT])
        nearest = np.zeros_like(cores)
        best = np.full(foreground.shape, np.inf, dtype=np.float32)
        for i in ids:
            distance = cv2.distanceTransform(
                (cores != i).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            # On a pixel grid squared distances are integers. Remove tiny
            # SIMD differences so exact ties stay with the leftmost core.
            distance = np.rint(np.square(distance))
            closer = foreground & (distance < best)
            best[closer] = distance[closer]
            nearest[closer] = i

        if output is labels:
            output = labels.copy()
        patch = output[y:y+h, x:x+w]
        for i in ids:
            pixels = nearest == i
            dx, dy, width, height = cv2.boundingRect(pixels.astype(np.uint8))
            area = int(np.count_nonzero(pixels))
            patch[pixels] = next_label
            regions.append(dict(
                label=next_label, split_from=label, x=x + dx, y=y + dy,
                width=width, height=height, area=area, height_ratio=height / rows,
                aspect_ratio=width / height, fill_ratio=area / (width * height)
            ))
            next_label += 1

    return sorted(regions, key=lambda r: r["x"]), output


def detect_character_regions(
    binary_image,
    return_labels=False,
    *,
    segmentation_mode="standard",
    split_radius_ratio=0.04
):
    if segmentation_mode not in SEGMENTATION_MODES:
        raise ValueError(f"Unknown segmentation mode: {segmentation_mode}")
    if segmentation_mode == "split" and split_radius_ratio not in SPLIT_RADIUS_RATIOS:
        raise ValueError(f"Unsupported split radius ratio: {split_radius_ratio}")
    relaxed = segmentation_mode == "relaxed"
    max_height_ratio = 0.95 if relaxed else 0.75

    image_height, image_width = binary_image.shape

    # Connected Component Analysis
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_image,
            connectivity=8
        )
    )

    character_regions = []

    # Skip background label
    for label in range(1, num_labels):

        x, y, width, height, area = stats[label]

        if width <= 0 or height <= 0:
            continue

        # Calculate character height ratio
        height_ratio = height / image_height

        if not 0.18 <= height_ratio <= max_height_ratio:
            continue

        # Calculate character aspect ratio
        aspect_ratio = width / height

        if not 0.08 <= aspect_ratio <= 1.1:
            continue

        # Calculate foreground fill ratio
        fill_ratio = area / (width * height)

        if not 0.12 <= fill_ratio <= 0.90:
            continue

        # Relaxed crops may clip the top or bottom, never the sides.
        if x <= 0 or x + width >= image_width:
            continue
        if not relaxed and (y <= 0 or y + height >= image_height):
            continue

        # Store valid character-like region
        character_regions.append({
            "label": int(label),
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area": int(area),
            "height_ratio": height_ratio,
            "aspect_ratio": aspect_ratio,
            "fill_ratio": fill_ratio
        })

    # Sort regions from left to right
    character_regions.sort(
        key=lambda region: region["x"]
    )

    if segmentation_mode == "grouping":
        character_regions, labels = _group_fragments(character_regions, stats, labels)
    elif segmentation_mode == "split":
        character_regions, labels = _split_wide_components(
            character_regions, stats, labels, split_radius_ratio
        )

    # Return labels when required
    if return_labels:
        return character_regions, labels

    return character_regions

# ==========================================
# CHARACTER ALIGNMENT ANALYSIS
# ==========================================

def analyze_character_alignment(
    character_regions,
    min_characters=3,
    max_slope=0.6,
    alignment_tolerance=0.35
):

    # Reject candidates with insufficient regions
    if len(character_regions) < min_characters:
        return []

    # Obtain character heights
    heights = [
        region["height"]
        for region in character_regions
    ]

    median_height = np.median(heights)

    # Filter inconsistent character heights
    valid_regions = []

    for region in character_regions:

        height_ratio = (
            region["height"] / median_height
        )

        if 0.45 <= height_ratio <= 2.2:
            valid_regions.append(region)

    if len(valid_regions) < min_characters:
        return []

    # Obtain character baseline coordinates
    x_positions = np.array([
        region["x"] + region["width"] / 2
        for region in valid_regions
    ])

    y_positions = np.array([
        region["y"] + region["height"]
        for region in valid_regions
    ])

    tolerance = (
        median_height * alignment_tolerance
    )

    best_regions = []
    best_error = float("inf")

    # Test possible character baselines
    for i in range(len(valid_regions)):

        for j in range(i + 1, len(valid_regions)):

            dx = x_positions[j] - x_positions[i]

            if abs(dx) < 1:
                continue

            slope = (
                y_positions[j] - y_positions[i]
            ) / dx

            if abs(slope) > max_slope:
                continue

            intercept = (
                y_positions[i]
                - slope * x_positions[i]
            )

            predicted_y = (
                slope * x_positions + intercept
            )

            errors = np.abs(
                y_positions - predicted_y
            )

            aligned_indices = np.where(
                errors <= tolerance
            )[0]

            aligned_regions = [
                valid_regions[k]
                for k in aligned_indices
            ]

            mean_error = np.mean(
                errors[aligned_indices]
            )

            if (
                len(aligned_regions) > len(best_regions)
                or (
                    len(aligned_regions) == len(best_regions)
                    and mean_error < best_error
                )
            ):

                best_regions = aligned_regions
                best_error = mean_error

    if len(best_regions) < min_characters:
        return []

    best_regions.sort(
        key=lambda region: region["x"]
    )

    return best_regions

# ==========================================
# PLATE CANDIDATE SELECTION
# ==========================================

def select_best_plate_candidate(
    all_aligned_regions,
    min_characters=3
):

    # Calculate score for every candidate
    candidate_scores = [
        len(regions)
        for regions in all_aligned_regions
    ]

    # Check whether candidates exist
    if not candidate_scores:
        return None, candidate_scores

    # Find highest score
    best_score = max(candidate_scores)

    # Reject insufficient character regions
    if best_score < min_characters:
        return None, candidate_scores

    # Check for multiple candidates with equal scores
    best_indices = [
        index
        for index, score in enumerate(candidate_scores)
        if score == best_score
    ]

    if len(best_indices) != 1:
        return None, candidate_scores

    # Select best candidate
    best_index = best_indices[0]

    return best_index, candidate_scores

# ==========================================
# INDIVIDUAL CHARACTER SEGMENTATION
# ==========================================

def segment_individual_characters(
    binary_image, *, segmentation_mode="standard", split_radius_ratio=0.04
):

    # Detect character regions and obtain labels
    character_regions, labels = detect_character_regions(
        binary_image,
        return_labels=True,
        segmentation_mode=segmentation_mode,
        split_radius_ratio=split_radius_ratio
    )

    # Filter regions based on alignment
    aligned_regions = analyze_character_alignment(
        character_regions
    )

    if segmentation_mode == "split":
        # A partial partition would silently discard original foreground.
        # Discard that alternative if alignment kept only some of its parts.
        retained = {r["split_from"] for r in aligned_regions if "split_from" in r}
        if any(r.get("split_from") in retained and r not in aligned_regions
               for r in character_regions):
            return [], []

    # Sort characters from left to right
    aligned_regions.sort(
        key=lambda region: region["x"]
    )

    segmented_characters = []

    for region in aligned_regions:

        x = region["x"]
        y = region["y"]

        width = region["width"]
        height = region["height"]

        component_label = region["label"]

        # Crop corresponding label region
        label_region = labels[
            y:y + height,
            x:x + width
        ]

        # Isolate the current character only
        character_image = np.where(
            label_region == component_label,
            255,
            0
        ).astype(np.uint8)

        segmented_characters.append(
            character_image
        )

    return segmented_characters, aligned_regions


def detect_character_regions_tight(
    binary_image,
    *,
    min_height_ratio=0.12,
    max_height_ratio=0.98,
    min_aspect_ratio=0.08,
    max_aspect_ratio=1.1,
    min_fill_ratio=0.12,
    max_fill_ratio=0.90
):
    """Detect character-like components in a tightly cropped plate image.

    The standard detector rejects components that touch the image border
    because on a full car photo those are usually the plate frame. A plate
    crop is cut tight to the plate, so its first and last characters often
    touch the border. This variant keeps them and widens the height range.
    """
    image_height, image_width = binary_image.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )

    character_regions = []
    for label in range(1, num_labels):
        x, y, width, height, area = (int(value) for value in stats[label])
        if width <= 0 or height <= 0:
            continue
        if not min_height_ratio <= height / image_height <= max_height_ratio:
            continue
        aspect_ratio = width / height
        if not min_aspect_ratio <= aspect_ratio <= max_aspect_ratio:
            continue
        fill_ratio = area / (width * height)
        if not min_fill_ratio <= fill_ratio <= max_fill_ratio:
            continue
        character_regions.append({
            "label": label,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "area": area,
            "height_ratio": height / image_height,
            "aspect_ratio": aspect_ratio,
            "fill_ratio": fill_ratio
        })

    character_regions.sort(key=lambda region: region["x"])
    return character_regions, labels


PLATE_LINE_STRATEGIES = ("standard", "relaxed", "tight")


def segment_plate_lines(binary_image, strategy="standard"):
    """Segment every text line of a plate crop in reading order.

    ``segment_individual_characters`` keeps a single best-aligned row of
    characters. Malaysian plates are also issued in a two-line layout (for
    example ``BJA`` above ``3881``), so this helper clusters the detected
    characters into text lines, aligns each line separately and returns the
    lines top to bottom, each read left to right.

    ``strategy`` selects the component filter: ``"standard"`` and
    ``"relaxed"`` reuse :func:`detect_character_regions`; ``"tight"`` uses
    :func:`detect_character_regions_tight`, which keeps glyphs touching the
    crop border.

    Returns ``(characters, regions)`` like ``segment_individual_characters``.
    Each region carries a ``"line"`` index (0 = top line).
    """
    if strategy not in PLATE_LINE_STRATEGIES:
        raise ValueError(f"Unknown plate line strategy: {strategy}")

    if strategy == "tight":
        regions, labels = detect_character_regions_tight(binary_image)
    else:
        regions, labels = detect_character_regions(
            binary_image, return_labels=True, segmentation_mode=strategy
        )

    if not regions:
        return [], []

    median_height = float(np.median([region["height"] for region in regions]))
    lines = []

    for region in sorted(
        regions, key=lambda item: item["y"] + item["height"] / 2.0
    ):
        center_y = region["y"] + region["height"] / 2.0
        for line in lines:
            if abs(center_y - line["center_y"]) <= 0.5 * min(
                median_height, line["height"]
            ):
                line["regions"].append(region)
                line["center_y"] = float(np.mean([
                    item["y"] + item["height"] / 2.0
                    for item in line["regions"]
                ]))
                break
        else:
            lines.append({
                "center_y": center_y,
                "height": region["height"],
                "regions": [region]
            })

    lines.sort(key=lambda line: line["center_y"])

    characters = []
    aligned_regions = []

    for line_index, line in enumerate(lines):
        line_regions = sorted(line["regions"], key=lambda item: item["x"])
        if len(line_regions) >= 2:
            aligned = analyze_character_alignment(
                line_regions, min_characters=2
            )
            if aligned:
                line_regions = aligned

        for region in line_regions:
            x, y = region["x"], region["y"]
            width, height = region["width"], region["height"]
            label_region = labels[y:y + height, x:x + width]
            characters.append(
                np.where(label_region == region["label"], 255, 0).astype(
                    np.uint8
                )
            )
            aligned_region = dict(region)
            aligned_region["line"] = line_index
            aligned_regions.append(aligned_region)

    return characters, aligned_regions


# ==========================================
# SEGMENTATION QUALITY SCORING
# ==========================================

def calculate_segmentation_quality(
    binary_image,
    segmented_characters,
    character_regions
):

    character_count = len(character_regions)

    # Reject insufficient character regions
    if character_count < 3:
        return 0.0

    # 1. Character Count Score (40 marks)
    count_score = min(character_count / 8, 1.0) * 40

    # 2. Height Consistency Score (25 marks)
    heights = np.array([
        region["height"]
        for region in character_regions
    ], dtype=float)

    mean_height = np.mean(heights)

    height_variation = (
        np.std(heights) / mean_height
    )

    height_score = max(
        0,
        1 - height_variation
    ) * 25

    # 3. Baseline Alignment Score (15 marks)
    x_positions = np.array([
        region["x"] + region["width"] / 2
        for region in character_regions
    ])

    y_positions = np.array([
        region["y"] + region["height"]
        for region in character_regions
    ])

    if np.ptp(x_positions) > 0:

        slope, intercept = np.polyfit(
            x_positions,
            y_positions,
            1
        )

        predicted_y = (
            slope * x_positions + intercept
        )

        alignment_error = np.mean(
            np.abs(y_positions - predicted_y)
        ) / mean_height

        alignment_score = max(
            0,
            1 - alignment_error
        ) * 15

    else:

        alignment_score = 0

    # 4. Foreground Quality Score (20 marks)
    total_white_pixels = np.count_nonzero(
        binary_image
    )

    character_white_pixels = sum(
        np.count_nonzero(character)
        for character in segmented_characters
    )

    if total_white_pixels > 0:

        foreground_ratio = (
            character_white_pixels
            / total_white_pixels
        )

        foreground_score = min(
            foreground_ratio,
            1.0
        ) * 20

    else:

        foreground_score = 0

    # Calculate total quality score
    total_score = (
        count_score
        + height_score
        + alignment_score
        + foreground_score
    )

    return round(float(total_score), 2)

# ==========================================
# AUTOMATIC THRESHOLD PARAMETER SELECTION
# ==========================================

def automatic_threshold_selection(image, threshold_mode="full"):

    threshold_results = []

    # --------------------------------------
    # Select thresholding configurations
    # --------------------------------------

    if threshold_mode == "full":

        global_values = [
            80, 100, 110, 120, 128, 140, 160,
            180, 200, 210, 220, 225, 230, 235
        ]

        adaptive_parameters = [
            (block_size, c_value)
            for block_size in [21, 31, 41]
            for c_value in [-5, -10, -15, -20]
        ]

    elif threshold_mode == "reduced":

        global_values = [
            128, 180, 200, 220, 230
        ]

        adaptive_parameters = [
            (21, -5),
            (21, -10),
            (31, -15)
        ]

    elif threshold_mode == "remaining":

        global_values = [
            80, 100, 110, 120, 140,
            160, 210, 225, 235
        ]

        adaptive_parameters = [
            (21, -15),
            (21, -20),
            (31, -5),
            (31, -10),
            (31, -20),
            (41, -5),
            (41, -10),
            (41, -15),
            (41, -20)
        ]

    else:

        raise ValueError(
            "Invalid threshold mode. "
            "Use 'full', 'reduced' or 'remaining'."
        )

    # --------------------------------------
    # Generate Global Thresholding results
    # --------------------------------------

    for threshold in global_values:

        binary_image = global_thresholding(
            image,
            threshold=threshold
        )

        threshold_results.append({
            "method": "Global",
            "parameters": f"T={threshold}",
            "binary_image": binary_image
        })

    # --------------------------------------
    # Generate Otsu Thresholding result
    # --------------------------------------

    if threshold_mode != "remaining":

        optimal_threshold, binary_image = (
            otsu_thresholding(image)
        )

        threshold_results.append({
            "method": "Otsu",
            "parameters": f"T={optimal_threshold:.0f}",
            "binary_image": binary_image
        })

    # --------------------------------------
    # Generate Adaptive Thresholding results
    # --------------------------------------

    for block_size, c_value in adaptive_parameters:

        binary_image = adaptive_thresholding(
            image,
            block_size=block_size,
            c_value=c_value
        )

        threshold_results.append({
            "method": "Adaptive",
            "parameters": (
                f"Block={block_size}, C={c_value}"
            ),
            "binary_image": binary_image
        })

    # --------------------------------------
    # Evaluate every thresholding result
    # --------------------------------------

    for result in threshold_results:

        binary_image = result["binary_image"]

        characters, regions = (
            segment_individual_characters(
                binary_image
            )
        )

        quality_score = calculate_segmentation_quality(
            binary_image,
            characters,
            regions
        )

        result["characters"] = characters
        result["regions"] = regions
        result["character_count"] = len(characters)
        result["quality_score"] = quality_score

    # --------------------------------------
    # Rank results by quality score
    # --------------------------------------

    threshold_results.sort(
        key=lambda result: result["quality_score"],
        reverse=True
    )

    # --------------------------------------
    # Select highest-scoring result
    # --------------------------------------

    if (
        not threshold_results
        or threshold_results[0]["quality_score"] <= 0
    ):

        return None, threshold_results

    best_result = threshold_results[0]

    return best_result, threshold_results

# ==========================================
# AUTOMATIC CANNY PARAMETER SELECTION
# ==========================================

def automatic_canny_selection(image):

    grayscale_image = convert_to_grayscale(image)

    canny_parameters = [
        (50, 150),
        (30, 90),
        (70, 210)
    ]

    canny_results = []

    for low_threshold, high_threshold in canny_parameters:

        # Step 1: Canny Edge Detection
        canny_image = canny_edge_detection(
            grayscale_image,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )

        # Step 2: Morphological Closing
        closing_image = morphological_closing(
            canny_image,
            kernel_width=15,
            kernel_height=5,
            iterations=1
        )

        # Step 3: Contour Detection
        contours = detect_contours(closing_image)

        # Step 4: Geometric Filtering
        candidates = filter_plate_candidates(
            contours,
            image.shape,
            min_area_ratio=0.0004,
            max_area_ratio=0.05,
            min_aspect_ratio=1.3,
            max_aspect_ratio=7.0,
            max_angle=45
        )

        # Step 5: Candidate Cropping
        cropped_images = []
        aligned_regions_list = []

        for candidate in candidates:

            cropped_image = crop_plate_candidate(
                image,
                candidate
            )

            cropped_images.append(cropped_image)

            # Global Thresholding for localization
            binary_image = global_thresholding(
                cropped_image,
                threshold=128
            )

            character_regions = detect_character_regions(
                binary_image
            )

            aligned_regions = analyze_character_alignment(
                character_regions
            )

            aligned_regions_list.append(
                aligned_regions
            )

        # Step 6: Select plate candidate
        best_index, candidate_scores = (
            select_best_plate_candidate(
                aligned_regions_list,
                min_characters=3
            )
        )

        # Prepare result
        result = {
            "low_threshold": low_threshold,
            "high_threshold": high_threshold,
            "contour_count": len(contours),
            "candidate_count": len(candidates),
            "quality_score": 0.0,
            "character_count": 0,
            "plate_found": False
        }

        # Step 7: Automatic Threshold Selection
        if best_index is not None:

            best_plate = cropped_images[best_index]

            best_threshold, ranked_thresholds = (
                automatic_threshold_selection(
                    best_plate
                )
            )

            if best_threshold is not None:

                result["plate_found"] = True

                result["plate_image"] = best_plate

                result["plate_candidate"] = (
                    candidates[best_index]
                )

                result["threshold_result"] = (
                    best_threshold
                )

                result["quality_score"] = (
                    best_threshold["quality_score"]
                )

                result["character_count"] = (
                    best_threshold["character_count"]
                )

        canny_results.append(result)

    # Rank all Canny results
    canny_results.sort(
        key=lambda result: result["quality_score"],
        reverse=True
    )

    # Check whether localization succeeded
    if (
        not canny_results
        or not canny_results[0]["plate_found"]
    ):
        return None, canny_results

    best_canny_result = canny_results[0]

    return best_canny_result, canny_results

# ==========================================
# AUTOMATIC MORPHOLOGICAL PARAMETER SELECTION
# ==========================================

def automatic_morphological_selection(image):

    grayscale_image = convert_to_grayscale(image)

    canny_parameters = [
        (50, 150),
        (30, 90),
        (70, 210)
    ]

    kernel_sizes = [
        (15, 5),
        (25, 7),
        (25, 15),
        (35, 9)
    ]

    morphological_results = []

    for low_threshold, high_threshold in canny_parameters:

        # Calculate Canny once for each parameter pair
        canny_image = canny_edge_detection(
            grayscale_image,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )

        for kernel_width, kernel_height in kernel_sizes:

            # Step 1: Morphological Closing
            closing_image = morphological_closing(
                canny_image,
                kernel_width=kernel_width,
                kernel_height=kernel_height,
                iterations=1
            )

            # Step 2: Contour Detection
            contours = detect_contours(closing_image)

            # Step 3: Geometric Filtering
            candidates = filter_plate_candidates(
                contours,
                image.shape,
                min_area_ratio=0.0004,
                max_area_ratio=0.05,
                min_aspect_ratio=1.3,
                max_aspect_ratio=7.0,
                max_angle=45
            )

            cropped_images = []
            aligned_regions_list = []

            # Step 4: Candidate Analysis
            for candidate in candidates:

                cropped_image = crop_plate_candidate(
                    image,
                    candidate
                )

                cropped_images.append(cropped_image)

                binary_image = global_thresholding(
                    cropped_image,
                    threshold=128
                )

                character_regions = detect_character_regions(
                    binary_image
                )

                aligned_regions = analyze_character_alignment(
                    character_regions
                )

                aligned_regions_list.append(
                    aligned_regions
                )

            # Step 5: Select plate candidate
            best_index, candidate_scores = (
                select_best_plate_candidate(
                    aligned_regions_list,
                    min_characters=3
                )
            )

            # Prepare result
            result = {
                "low_threshold": low_threshold,
                "high_threshold": high_threshold,
                "kernel_width": kernel_width,
                "kernel_height": kernel_height,
                "contour_count": len(contours),
                "candidate_count": len(candidates),
                "quality_score": 0.0,
                "character_count": 0,
                "plate_found": False
            }

            # Step 6: Automatic Threshold Selection
            if best_index is not None:

                best_plate = cropped_images[best_index]

                best_threshold, ranked_thresholds = (
                    automatic_threshold_selection(
                        best_plate
                    )
                )

                if best_threshold is not None:

                    result["plate_found"] = True

                    result["plate_image"] = best_plate

                    result["plate_candidate"] = (
                        candidates[best_index]
                    )

                    result["threshold_result"] = (
                        best_threshold
                    )

                    result["quality_score"] = (
                        best_threshold["quality_score"]
                    )

                    result["character_count"] = (
                        best_threshold["character_count"]
                    )

            morphological_results.append(result)

    # Rank all parameter combinations
    morphological_results.sort(
        key=lambda result: result["quality_score"],
        reverse=True
    )

    # Check whether localization succeeded
    if (
        not morphological_results
        or not morphological_results[0]["plate_found"]
    ):
        return None, morphological_results

    best_result = morphological_results[0]

    return best_result, morphological_results

# ==========================================
# AUTOMATIC GEOMETRIC PARAMETER SELECTION
# ==========================================

def automatic_geometric_selection(image):

    grayscale_image = convert_to_grayscale(image)

    canny_parameters = [
        (50, 150),
        (30, 90),
        (70, 210)
    ]

    kernel_sizes = [
        (15, 5),
        (25, 7),
        (25, 15),
        (35, 9)
    ]

    min_area_values = [
        0.0004, 0.0002, 0.0008
    ]

    min_aspect_values = [
        1.3, 1.15, 1.5
    ]

    max_angle_values = [
        45, 30, 60
    ]

    geometric_results = []

    # Test Canny parameters
    for low, high in canny_parameters:

        canny_image = canny_edge_detection(
            grayscale_image,
            low_threshold=low,
            high_threshold=high
        )

        # Test morphological kernel sizes
        for kernel_width, kernel_height in kernel_sizes:

            closing_image = morphological_closing(
                canny_image,
                kernel_width=kernel_width,
                kernel_height=kernel_height,
                iterations=1
            )

            contours = detect_contours(
                closing_image
            )

            # Obtain candidates using the widest conditions
            all_candidates = filter_plate_candidates(
                contours,
                image.shape,
                min_area_ratio=0.0002,
                max_area_ratio=0.05,
                min_aspect_ratio=1.15,
                max_aspect_ratio=7.0,
                max_angle=60
            )

            # Cache previously calculated results
            candidate_cache = {}
            threshold_cache = {}

            # Test geometric parameter combinations
            for min_area in min_area_values:

                for min_aspect in min_aspect_values:

                    for max_angle in max_angle_values:

                        valid_indices = []

                        # Apply geometric filtering
                        for index, candidate in enumerate(
                            all_candidates
                        ):

                            if (
                                candidate["area_ratio"] >= min_area
                                and candidate["aspect_ratio"] >= min_aspect
                                and abs(candidate["angle"]) <= max_angle
                            ):

                                valid_indices.append(index)

                        aligned_regions_list = []

                        # Analyze valid candidates
                        for index in valid_indices:

                            if index not in candidate_cache:

                                cropped_image = crop_plate_candidate(
                                    image,
                                    all_candidates[index]
                                )

                                binary_image = global_thresholding(
                                    cropped_image,
                                    threshold=128
                                )

                                character_regions = detect_character_regions(
                                    binary_image
                                )

                                aligned_regions = analyze_character_alignment(
                                    character_regions
                                )

                                candidate_cache[index] = {
                                    "cropped_image": cropped_image,
                                    "aligned_regions": aligned_regions
                                }

                            aligned_regions_list.append(
                                candidate_cache[index]["aligned_regions"]
                            )

                        # Select plate candidate
                        best_index, candidate_scores = (
                            select_best_plate_candidate(
                                aligned_regions_list,
                                min_characters=3
                            )
                        )

                        result = {
                            "low_threshold": low,
                            "high_threshold": high,
                            "kernel_width": kernel_width,
                            "kernel_height": kernel_height,
                            "min_area_ratio": min_area,
                            "min_aspect_ratio": min_aspect,
                            "max_angle": max_angle,
                            "contour_count": len(contours),
                            "candidate_count": len(valid_indices),
                            "character_count": 0,
                            "quality_score": 0.0,
                            "plate_found": False
                        }

                        if best_index is not None:

                            original_index = valid_indices[
                                best_index
                            ]

                            best_plate = candidate_cache[
                                original_index
                            ]["cropped_image"]

                            # Reuse threshold results
                            if original_index not in threshold_cache:

                                best_threshold, _ = (
                                    automatic_threshold_selection(
                                        best_plate
                                    )
                                )

                                threshold_cache[
                                    original_index
                                ] = best_threshold

                            best_threshold = threshold_cache[
                                original_index
                            ]

                            if best_threshold is not None:

                                result["plate_found"] = True

                                result["plate_image"] = best_plate

                                result["plate_candidate"] = (
                                    all_candidates[original_index]
                                )

                                result["threshold_result"] = (
                                    best_threshold
                                )

                                result["character_count"] = (
                                    best_threshold["character_count"]
                                )

                                result["quality_score"] = (
                                    best_threshold["quality_score"]
                                )

                        geometric_results.append(result)

    # Rank all geometric combinations
    geometric_results.sort(
        key=lambda result: (
            result["quality_score"],
            result["min_area_ratio"] == 0.0004
            and result["min_aspect_ratio"] == 1.3
            and result["max_angle"] == 45
        ),
        reverse=True
    )

    if (
        not geometric_results
        or not geometric_results[0]["plate_found"]
    ):

        return None, geometric_results

    return geometric_results[0], geometric_results

# ==========================================
# PRELIMINARY PLATE CANDIDATE EVALUATION
# ==========================================

def evaluate_plate_candidate(image):

    _, otsu_binary = otsu_thresholding(image)

    binary_results = [
        global_thresholding(image, threshold=128),

            global_thresholding(image, threshold=180),
            global_thresholding(image, threshold=220),
            global_thresholding(image, threshold=230),

        otsu_binary,

        adaptive_thresholding(
            image, block_size=21, c_value=-10
        ),

        adaptive_thresholding(
            image, block_size=21, c_value=-20
        ),

        adaptive_thresholding(
            image, block_size=31, c_value=-15
        )
    ]

    best_score = 0.0
    best_count = 0

    for binary_image in binary_results:

        characters, regions = (
            segment_individual_characters(
                binary_image
            )
        )

        score = calculate_segmentation_quality(
            binary_image,
            characters,
            regions
        )

        if score > best_score:

            best_score = score

            best_count = len(characters)

    return best_score, best_count

# ==========================================
# IMPROVED AUTOMATIC GEOMETRIC SELECTION V2
# ==========================================

def automatic_geometric_selection_v2(image):

    grayscale_image = convert_to_grayscale(image)

    canny_parameters = [
        (50, 150),
        (30, 90),
        (70, 210)
    ]

    kernel_sizes = [
        (15, 5),
        (25, 7),
        (25, 15),
        (35, 9)
    ]

    min_area_values = [
        0.0004, 0.0002, 0.0008
    ]

    min_aspect_values = [
        1.3, 1.15, 1.5
    ]

    max_angle_values = [
        45, 30, 60
    ]

    geometric_results = []

    for low, high in canny_parameters:

        canny_image = canny_edge_detection(
            grayscale_image,
            low_threshold=low,
            high_threshold=high
        )

        for kw, kh in kernel_sizes:

            closing_image = morphological_closing(
                canny_image,
                kernel_width=kw,
                kernel_height=kh,
                iterations=1
            )

            contours = detect_contours(
                closing_image
            )

            all_candidates = filter_plate_candidates(
                contours,
                image.shape,
                min_area_ratio=0.0002,
                max_area_ratio=0.05,
                min_aspect_ratio=1.15,
                max_aspect_ratio=7.0,
                max_angle=60
            )

            # Cache candidate evaluation results
            candidate_cache = {}

            # Cache complete threshold results
            threshold_cache = {}

            # Preliminary evaluation
            for index, candidate in enumerate(
                all_candidates
            ):

                cropped_image = crop_plate_candidate(
                    image,
                    candidate
                )

                score, count = evaluate_plate_candidate(
                    cropped_image
                )

                candidate_cache[index] = {
                    "cropped_image": cropped_image,
                    "preliminary_score": score,
                    "character_count": count
                }

            # Evaluate geometric combinations
            for min_area in min_area_values:

                for min_aspect in min_aspect_values:

                    for max_angle in max_angle_values:

                        valid_indices = []

                        for index, candidate in enumerate(
                            all_candidates
                        ):

                            if (
                                candidate["area_ratio"] >= min_area
                                and candidate["aspect_ratio"] >= min_aspect
                                and abs(candidate["angle"]) <= max_angle
                            ):

                                valid_indices.append(index)

                        # Retain candidates with valid scores
                        ranked_indices = [
                            index
                            for index in valid_indices
                            if candidate_cache[index][
                                "preliminary_score"
                            ] > 0
                        ]

                        # Rank candidates
                        ranked_indices.sort(
                            key=lambda index: candidate_cache[
                                index
                            ]["preliminary_score"],
                            reverse=True
                        )

                        # Select top three candidates
                        shortlisted_indices = (
                            ranked_indices[:3]
                        )

                        result = {
                            "low_threshold": low,
                            "high_threshold": high,
                            "kernel_width": kw,
                            "kernel_height": kh,
                            "min_area_ratio": min_area,
                            "min_aspect_ratio": min_aspect,
                            "max_angle": max_angle,
                            "contour_count": len(contours),
                            "candidate_count": len(valid_indices),
                            "shortlisted_count": len(shortlisted_indices),
                            "character_count": 0,
                            "quality_score": 0.0,
                            "plate_found": False
                        }

                        # Full threshold optimization
                        for index in shortlisted_indices:

                            cropped_image = candidate_cache[
                                index
                            ]["cropped_image"]

                            if index not in threshold_cache:

                                best_threshold, _ = (
                                    automatic_threshold_selection(
                                        cropped_image
                                    )
                                )

                                threshold_cache[index] = (
                                    best_threshold
                                )

                            best_threshold = threshold_cache[
                                index
                            ]

                            if best_threshold is None:
                                continue

                            score = best_threshold[
                                "quality_score"
                            ]

                            if score > result["quality_score"]:

                                result["plate_found"] = True

                                result["plate_image"] = (
                                    cropped_image
                                )

                                result["plate_candidate"] = (
                                    all_candidates[index]
                                )

                                result["threshold_result"] = (
                                    best_threshold
                                )

                                result["character_count"] = (
                                    best_threshold["character_count"]
                                )

                                result["quality_score"] = score

                        geometric_results.append(result)

    # Rank all results
    geometric_results.sort(
        key=lambda result: (
            result["quality_score"],
            result["min_area_ratio"] == 0.0004
            and result["min_aspect_ratio"] == 1.3
            and result["max_angle"] == 45
        ),
        reverse=True
    )

    if (
        not geometric_results
        or not geometric_results[0]["plate_found"]
    ):

        return None, geometric_results

    return geometric_results[0], geometric_results