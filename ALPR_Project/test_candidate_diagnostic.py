import cv2
import numpy as np

import sys

from pathlib import Path

from modules.image_enhancement import (
    gaussian_smoothing,
    unsharp_masking
)

from modules.colour_image_processing import (
    hsv_histogram_equalization
)

from modules.image_segmentation import (
    convert_to_grayscale,
    canny_edge_detection,
    morphological_closing,
    detect_contours,
    filter_plate_candidates,
    crop_plate_candidate,
    global_thresholding,
    detect_character_regions,
    analyze_character_alignment,
    automatic_threshold_selection
)


# ==========================================
# PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Select image from terminal argument
image_name = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "car02.JPG"
)

image_path = BASE_DIR / "dataset" / image_name

# Select contour retrieval mode
contour_mode = (
    sys.argv[2].lower()
    if len(sys.argv) > 2
    else "external"
)

if contour_mode not in ["external", "list"]:

    raise ValueError(
        "Contour mode must be external or list."
    )

print("Contour Retrieval Mode:", contour_mode)

OUTPUT_DIR = (
    BASE_DIR /
    "outputs" /
    "candidate_diagnostic" /
    Path(image_name).stem /
    contour_mode
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(
        f"Unable to load {image_name}"
    )

print("Diagnostic Image:", image_name)
print("Image Shape:", image.shape)


# ==========================================
# SELECT OR LOAD GROUND TRUTH REGION
# ==========================================

reference_path = OUTPUT_DIR.parent / "ground_truth.npy"

height, width = image.shape[:2]

if reference_path.exists():

    ground_truth = np.load(reference_path)

    print("Existing Ground Truth Loaded.")

else:

    # Stage 1: Select target vehicle

    scale = min(1000 / width, 800 / height, 1.0)

    preview = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    x, y, w, h = cv2.selectROI(
        "Stage 1 - Select Vehicle",
        preview,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise ValueError("No vehicle selected.")

    scale_x = width / preview.shape[1]
    scale_y = height / preview.shape[0]

    vx1 = int(x * scale_x)
    vy1 = int(y * scale_y)

    vx2 = int((x + w) * scale_x)
    vy2 = int((y + h) * scale_y)

    vehicle_crop = image[vy1:vy2, vx1:vx2]

    # Stage 2: Select actual license plate

    ch, cw = vehicle_crop.shape[:2]

    zoom_scale = min(1000 / cw, 750 / ch)

    zoomed_vehicle = cv2.resize(
        vehicle_crop,
        (int(cw * zoom_scale), int(ch * zoom_scale)),
        interpolation=cv2.INTER_LINEAR
    )

    px, py, pw, ph = cv2.selectROI(
        "Stage 2 - Select Actual License Plate",
        zoomed_vehicle,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if pw == 0 or ph == 0:
        raise ValueError("No license plate selected.")

    sx = cw / zoomed_vehicle.shape[1]
    sy = ch / zoomed_vehicle.shape[0]

    x1 = vx1 + px * sx
    y1 = vy1 + py * sy

    x2 = vx1 + (px + pw) * sx
    y2 = vy1 + (py + ph) * sy

    ground_truth = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float32)

    np.save(reference_path, ground_truth)

    print("Ground Truth Saved.")

# Save ground truth visualization

ground_truth_display = image.copy()

cv2.drawContours(
    ground_truth_display,
    [ground_truth.astype(np.int32)],
    -1,
    (255, 0, 0),
    4
)

cv2.imwrite(
    str(OUTPUT_DIR.parent / "ground_truth_preview.png"),
    ground_truth_display
)

# ==========================================
# CALCULATE REGION OVERLAP (IoU)
# ==========================================

def calculate_iou(box, ground_truth):

    box = cv2.convexHull(
        np.asarray(box, dtype=np.float32)
    )

    ground_truth = cv2.convexHull(
        ground_truth
    )

    intersection, _ = cv2.intersectConvexConvex(
        box,
        ground_truth
    )

    box_area = cv2.contourArea(box)

    truth_area = cv2.contourArea(ground_truth)

    union = box_area + truth_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==========================================
# TEST PARAMETERS
# ==========================================

profiles = [
    ("Default", 3, 1.0, 1.0, True),
    ("Stronger_Smoothing", 5, 1.2, 1.0, True),
    ("Reduced_Sharpening", 3, 1.0, 0.5, True),
    ("Without_HSV", 3, 1.0, 1.0, False)
]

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


# ==========================================
# CANDIDATE DIAGNOSTIC TESTING
# ==========================================

for name, ksize, sigma, amount, use_hsv in profiles:

    enhanced = gaussian_smoothing(
        image,
        ksize=ksize,
        sigma=sigma
    )

    enhanced = unsharp_masking(
        enhanced,
        amount=amount
    )

    if use_hsv:
        enhanced = hsv_histogram_equalization(
            enhanced
        )

    grayscale = convert_to_grayscale(enhanced)

    best_iou = 0.0
    best_candidate = None
    best_parameters = None
    best_raw_iou = 0.0

    for low, high in canny_parameters:

        edges = canny_edge_detection(
            grayscale,
            low_threshold=low,
            high_threshold=high
        )

        for kw, kh in kernel_sizes:

            closing = morphological_closing(
                edges,
                kernel_width=kw,
                kernel_height=kh,
                iterations=1
            )

            # Compare contour retrieval modes
            if contour_mode == "external":

                contours = detect_contours(closing)

            else:

                contours, _ = cv2.findContours(
                    closing.copy(),
                    cv2.RETR_LIST,
                    cv2.CHAIN_APPROX_SIMPLE
                )

            # Check raw contours before geometric filtering
            for contour in contours:

                rect = cv2.minAreaRect(contour)

                rect_width, rect_height = rect[1]

                if rect_width <= 0 or rect_height <= 0:
                    continue

                box = cv2.boxPoints(rect)

                raw_iou = calculate_iou(
                    box,
                    ground_truth
                )

                best_raw_iou = max(
                    best_raw_iou,
                    raw_iou
                )

            candidates = filter_plate_candidates(
                contours,
                image.shape,
                min_area_ratio=0.0002,
                max_area_ratio=0.05,
                min_aspect_ratio=1.15,
                max_aspect_ratio=7.0,
                max_angle=60
            )

            for candidate in candidates:

                iou = calculate_iou(
                    candidate["box"],
                    ground_truth
                )

                if iou > best_iou:

                    best_iou = iou
                    best_candidate = candidate

                    best_parameters = (
                        low, high, kw, kh
                    )

    print("\n==========================================")
    print("Enhancement Profile:", name)
    print(
        "Best Raw Contour IoU:",
        round(best_raw_iou, 4)
    )
    print("Best Plate Overlap:", round(best_iou, 4))
    print("Parameters:", best_parameters)

    if best_candidate is None:

        print("No overlapping candidate found.")
        continue

    cropped_plate = crop_plate_candidate(
        enhanced,
        best_candidate
    )

    print(
        "Cropped Plate Shape:",
        cropped_plate.shape
    )

    print(
        "Candidate Area Ratio:",
        round(best_candidate["area_ratio"], 6)
    )

    print(
        "Candidate Aspect Ratio:",
        round(best_candidate["aspect_ratio"], 3)
    )

    print(
        "Candidate Angle:",
        round(best_candidate["angle"], 2)
    )

    # Test existing preliminary threshold
    global_binary = global_thresholding(
        cropped_plate,
        threshold=128
    )

    regions = detect_character_regions(
        global_binary
    )

    aligned = analyze_character_alignment(
        regions
    )

    print(
        "Global 128 Regions:",
        len(regions)
    )

    print(
        "Global 128 Aligned:",
        len(aligned)
    )

        # Extended Global Threshold Testing
    if name == "Stronger_Smoothing":

        print("\nEXTENDED GLOBAL THRESHOLD TEST")

        for t in [180, 200, 210, 220, 225, 230, 235, 240]:

            test_binary = global_thresholding(
                cropped_plate,
                threshold=t
            )

            test_regions = detect_character_regions(
                test_binary
            )

            test_aligned = analyze_character_alignment(
                test_regions
            )

            print(
                f"T={t} | "
                f"Regions: {len(test_regions)} | "
                f"Aligned: {len(test_aligned)}"
            )

            cv2.imwrite(
                str(OUTPUT_DIR / f"extended_global_{t}.png"),
                test_binary
            )

    # Test all available threshold methods
    best_threshold, _ = automatic_threshold_selection(
        cropped_plate
    )

    if best_threshold is not None:

        print(
            "Best Threshold:",
            best_threshold["method"],
            best_threshold["parameters"]
        )

        print(
            "Optimized Characters:",
            best_threshold["character_count"]
        )

        print(
            "Quality Score:",
            best_threshold["quality_score"]
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}_optimized.png"),
            best_threshold["binary_image"]
        )

    else:

        print("Threshold Optimization Failed")

    # Draw reference region and candidate
    display = image.copy()

    cv2.drawContours(
        display,
        [ground_truth.astype(np.int32)],
        -1,
        (255, 0, 0),
        4
    )

    cv2.drawContours(
        display,
        [best_candidate["box"]],
        -1,
        (0, 255, 0),
        3
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_localization.png"),
        display
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_cropped.png"),
        cropped_plate
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_global128.png"),
        global_binary
    )

print("\nDIAGNOSTIC TESTING COMPLETED")