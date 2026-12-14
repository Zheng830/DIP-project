import cv2
import numpy as np

from pathlib import Path

from modules.image_enhancement import (
    gaussian_smoothing,
    unsharp_masking,
    compute_fft,
    gaussian_lowpass_filter,
    gaussian_highpass_filter
)

from modules.colour_image_processing import (
    hsv_histogram_equalization
)

from modules.image_segmentation import (
    convert_to_grayscale,
    sobel_edge_detection,
    canny_edge_detection,
    morphological_closing,
    detect_contours,
    filter_plate_candidates,
    crop_plate_candidate,
    global_thresholding,
    otsu_thresholding,
    adaptive_thresholding,
    detect_character_regions,
    analyze_character_alignment,
    select_best_plate_candidate,
    segment_individual_characters,
    calculate_segmentation_quality,
    automatic_threshold_selection,
    automatic_canny_selection,
    automatic_morphological_selection,
    automatic_geometric_selection
)

from modules.automatic_pipeline import (
    automatic_enhancement_selection
)

# ==========================================
# REUSABLE MONTAGE FUNCTION
# ==========================================

def save_candidate_montage(
    images,
    output_dir,
    filename_prefix,
    columns=4,
    candidates_per_page=20
):

    cell_width = 300
    cell_height = 180
    label_height = 35

    if not images:
        print("No candidate images to display.")
        return

    for start in range(0, len(images), candidates_per_page):

        page_images = images[
            start:start + candidates_per_page
        ]

        rows = (
            len(page_images) + columns - 1
        ) // columns

        # Create montage canvas
        montage = np.full(
            (
                rows * cell_height,
                columns * cell_width,
                3
            ),
            240,
            dtype=np.uint8
        )

        for index, candidate_image in enumerate(page_images):

            row = index // columns
            col = index % columns

            # Convert grayscale or binary image to BGR
            if candidate_image.ndim == 2:

                candidate_image = cv2.cvtColor(
                    candidate_image,
                    cv2.COLOR_GRAY2BGR
                )

            height, width = candidate_image.shape[:2]

            # Maintain original aspect ratio
            scale = min(
                (cell_width - 20) / width,
                (cell_height - label_height - 10) / height
            )

            new_width = max(1, int(width * scale))
            new_height = max(1, int(height * scale))

            resized_image = cv2.resize(
                candidate_image,
                (new_width, new_height),
                interpolation=cv2.INTER_NEAREST
            )

            # Calculate display position
            x = col * cell_width + (
                cell_width - new_width
            ) // 2

            y = row * cell_height + label_height + (
                cell_height - label_height - new_height
            ) // 2

            # Place image into montage
            montage[
                y:y + new_height,
                x:x + new_width
            ] = resized_image

            # Draw candidate label
            cv2.putText(
                montage,
                f"P{start + index + 1}",
                (
                    col * cell_width + 10,
                    row * cell_height + 25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

            # Draw cell border
            cv2.rectangle(
                montage,
                (col * cell_width, row * cell_height),
                (
                    (col + 1) * cell_width - 1,
                    (row + 1) * cell_height - 1
                ),
                (180, 180, 180),
                1
            )

        # Save montage
        page = start // candidates_per_page + 1

        filename = f"{filename_prefix}_{page}.png"

        saved = cv2.imwrite(
            str(get_output_path(filename)),
            montage
        )

        print(f"{filename} saved: {saved}")

# ==========================================
# PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "outputs"

# Create output folder if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# ORGANIZED OUTPUT DIRECTORY
# ==========================================

def get_output_path(filename):

    prefix = filename[:2]

    if prefix in ["00", "01", "02", "03", "04", "05", "07"]:
        folder = "image_enhancement"

    elif prefix == "06":
        folder = "colour_image_processing"

    elif prefix in ["08", "09", "10", "11", "12", "13",
                    "14", "15", "16", "22", "23"]:
        folder = "plate_localization"

    elif prefix in ["17", "18", "19", "24", "25"]:
        folder = "thresholding"

    elif prefix in ["20", "21", "26", "27"]:
        folder = "character_segmentation"

    elif filename.startswith("closing_"):
        folder = "plate_localization"

    else:
        folder = "evaluation"

    folder_path = OUTPUT_DIR / folder

    folder_path.mkdir(parents=True, exist_ok=True)

    return folder_path / filename

# ==========================================
# LOAD TEST IMAGE
# ==========================================

image_path = DATASET_DIR / "car01.jpg"

image = cv2.imread(str(image_path))

# Check whether image is loaded successfully
if image is None:
    raise FileNotFoundError(
        f"Unable to load image: {image_path}"
    )

print("Image loaded successfully!")
print("Image Path:", image_path)
print("Image Shape:", image.shape)
print("Image Height:", image.shape[0])
print("Image Width:", image.shape[1])
print("Colour Channels:", image.shape[2])

# ==========================================
# TEST SPATIAL DOMAIN IMAGE ENHANCEMENT
# ==========================================

# Gaussian Smoothing
gaussian_result = gaussian_smoothing(
    image,
    ksize=3,
    sigma=1.0
)

# Save Gaussian result
cv2.imwrite(
    str(get_output_path("01_gaussian_smoothing.jpg")),
    gaussian_result
)

print("Gaussian Smoothing completed!")

# Unsharp Masking
unsharp_result = unsharp_masking(
    image,
    amount=1.0
)

# Save Unsharp result
cv2.imwrite(
    str(get_output_path("02_unsharp_masking.jpg")),
    unsharp_result
)

print("Unsharp Masking completed!")

# Save Original Image for comparison
cv2.imwrite(
    str(get_output_path("00_original_image.jpg")),
    image
)

# ==========================================
# TEST FREQUENCY DOMAIN IMAGE ENHANCEMENT
# ==========================================

# FFT and Magnitude Spectrum
fft_shifted, spectrum_image = compute_fft(image)

# Save Magnitude Spectrum
cv2.imwrite(
    str(get_output_path("03_magnitude_spectrum.jpg")),
    spectrum_image
)

print("FFT and Magnitude Spectrum completed!")

# Gaussian Low-Pass Filter
lowpass_result = gaussian_lowpass_filter(
    fft_shifted,
    d0=50
)

# Save Low-Pass result
cv2.imwrite(
    str(get_output_path("04_gaussian_lowpass.jpg")),
    lowpass_result
)

print("Gaussian Low-Pass Filter completed!")

# Gaussian High-Pass Filter
highpass_result = gaussian_highpass_filter(
    fft_shifted,
    d0=50
)

# Save High-Pass result
cv2.imwrite(
    str(get_output_path("05_gaussian_highpass.jpg")),
    highpass_result
)

print("Gaussian High-Pass Filter completed!")

# ==========================================
# TEST COLOUR IMAGE PROCESSING
# ==========================================

# HSV Histogram Equalization
he_result = hsv_histogram_equalization(image)

# Save Histogram Equalization result
cv2.imwrite(
    str(get_output_path("06_hsv_histogram_equalization.jpg")),
    he_result
)

print("HSV Histogram Equalization completed!")

# ==========================================
# COMBINED PREPROCESSING PIPELINE
# ==========================================

# Step 1: Noise Reduction
pipeline_smoothed = gaussian_smoothing(
    image,
    ksize=3,
    sigma=1.0
)

# Step 2: Image Sharpening
pipeline_sharpened = unsharp_masking(
    pipeline_smoothed,
    amount=1.0
)

# Step 3: Colour Image Processing
preprocessed_image = hsv_histogram_equalization(
    pipeline_sharpened
)

# Save final preprocessed image
cv2.imwrite(
    str(get_output_path("07_preprocessed_image.jpg")),
    preprocessed_image
)

print("Combined Preprocessing Pipeline completed!")

# ==========================================
# TEST IMAGE SEGMENTATION
# ==========================================

# Grayscale Conversion
grayscale_result = convert_to_grayscale(
    preprocessed_image
)

# Save grayscale result
cv2.imwrite(
    str(get_output_path("08_grayscale_image.png")),
    grayscale_result
)

print("Grayscale Conversion completed!")
print("Grayscale Image Shape:", grayscale_result.shape)

# Sobel Edge Detection
sobel_x, sobel_y, sobel_magnitude = sobel_edge_detection(
    grayscale_result,
    ksize=3
)

# Save Sobel X
cv2.imwrite(
    str(get_output_path("09_sobel_x.png")),
    sobel_x
)

# Save Sobel Y
cv2.imwrite(
    str(get_output_path("10_sobel_y.png")),
    sobel_y
)

# Save Gradient Magnitude
cv2.imwrite(
    str(get_output_path("11_sobel_magnitude.png")),
    sobel_magnitude
)

print("Sobel Edge Detection completed!")

# Canny Edge Detection
canny_result = canny_edge_detection(
    grayscale_result,
    low_threshold=50,
    high_threshold=150
)

# Save Canny result
cv2.imwrite(
    str(get_output_path("12_canny_edges.png")),
    canny_result
)

print("Canny Edge Detection completed!")

# Morphological Closing
closing_result = morphological_closing(
    canny_result,
    kernel_width=15,
    kernel_height=5,
    iterations=1
)

# Save Closing result
cv2.imwrite(
    str(get_output_path("13_morphological_closing.png")),
    closing_result
)

print("Morphological Closing completed!")

# ==========================================
# MORPHOLOGICAL CLOSING PARAMETER COMPARISON
# ==========================================

kernel_sizes = [
    (15, 5),
    (25, 7),
    (25, 15),
    (35, 9)
]

for width, height in kernel_sizes:

    closing_test = morphological_closing(
        canny_result,
        kernel_width=width,
        kernel_height=height,
        iterations=1
    )

    filename = f"closing_{width}x{height}.png"

    cv2.imwrite(
        str(get_output_path(filename)),
        closing_test
    )

    print(f"Closing {width}x{height} completed!")

# ==========================================
# CONTOUR DETECTION
# ==========================================

contours = detect_contours(closing_result)

# Create a copy of the original image
contour_image = image.copy()

# Draw all detected contours
cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    2
)

# Save contour detection result
cv2.imwrite(
    str(get_output_path("14_contour_detection.png")),
    contour_image
)

print("Contour Detection completed!")
print("Total Contours Detected:", len(contours))   

# ==========================================
# GEOMETRIC FILTERING
# ==========================================

plate_candidates = filter_plate_candidates(
    contours,
    image.shape,
    min_area_ratio=0.0004,
    max_area_ratio=0.05,
    min_aspect_ratio=1.3,
    max_aspect_ratio=7.0,
    max_angle=45
)

# Create image for visualization
candidate_image = image.copy()

for index, candidate in enumerate(plate_candidates):

    box = candidate["box"]

    # Draw candidate bounding rectangle
    cv2.drawContours(
        candidate_image,
        [box],
        -1,
        (0, 255, 0),
        3
    )

    # Candidate label
    x, y = box[0]

    cv2.putText(
        candidate_image,
        f"P{index + 1}",
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Print candidate properties
    print(
        f"Candidate {index + 1}: "
        f"Area Ratio = {candidate['area_ratio']:.4f}, "
        f"Aspect Ratio = {candidate['aspect_ratio']:.2f}, "
        f"Angle = {candidate['angle']:.2f}"
    )

# Save result
cv2.imwrite(
    str(get_output_path("15_plate_candidates.png")),
    candidate_image
)

print("Geometric Filtering completed!")
print("Total Contours:", len(contours))
print("Plate Candidates:", len(plate_candidates))

# ==========================================
# CANDIDATE REGION CROPPING
# ==========================================

cropped_candidates = []

for index, candidate in enumerate(plate_candidates):

    cropped_image = crop_plate_candidate(
        preprocessed_image,
        candidate
    )

    cropped_candidates.append(cropped_image)

    print(
        f"Candidate {index + 1} cropped: "
        f"{cropped_image.shape}"
    )

print("Candidate Region Cropping completed!")
print("Total Cropped Candidates:", len(cropped_candidates))

# ==========================================
# CANDIDATE MONTAGE
# ==========================================

save_candidate_montage(
    cropped_candidates,
    OUTPUT_DIR,
    "16_candidate_montage"
)

# ==========================================
# GLOBAL THRESHOLDING
# ==========================================

global_threshold_results = []

for index, cropped_image in enumerate(cropped_candidates):

    binary_image = global_thresholding(
        cropped_image,
        threshold=128
    )

    global_threshold_results.append(binary_image)

    print(f"Candidate P{index + 1} thresholding completed!")

print("Global Thresholding completed!")

# Save Global Thresholding Montage
save_candidate_montage(
    global_threshold_results,
    OUTPUT_DIR,
    "17_global_thresholding"
)

# ==========================================
# OTSU THRESHOLDING
# ==========================================

otsu_threshold_results = []

otsu_threshold_values = []

for index, cropped_image in enumerate(cropped_candidates):

    optimal_threshold, binary_image = otsu_thresholding(
        cropped_image
    )

    otsu_threshold_results.append(binary_image)

    otsu_threshold_values.append(optimal_threshold)

    print(
        f"Candidate P{index + 1}: "
        f"Otsu Threshold = {optimal_threshold:.2f}"
    )

print("Otsu Thresholding completed!")

# Save Otsu Thresholding Montage
save_candidate_montage(
    otsu_threshold_results,
    OUTPUT_DIR,
    "18_otsu_thresholding"
)

# ==========================================
# ADAPTIVE THRESHOLDING
# ==========================================

adaptive_threshold_results = []

for index, cropped_image in enumerate(cropped_candidates):

    binary_image = adaptive_thresholding(
        cropped_image,
        block_size=31,
        c_value=5
    )

    adaptive_threshold_results.append(binary_image)

    print(
        f"Candidate P{index + 1} "
        f"Adaptive Thresholding completed!"
    )

print("Adaptive Thresholding completed!")

# Save Adaptive Thresholding Montage
save_candidate_montage(
    adaptive_threshold_results,
    OUTPUT_DIR,
    "19_adaptive_thresholding"
)

# ==========================================
# CHARACTER-LIKE REGION ANALYSIS
# ==========================================

all_character_regions = []
character_detection_images = []

for index, binary_image in enumerate(
    global_threshold_results
):

    # Detect character-like regions
    character_regions = detect_character_regions(
        binary_image
    )

    all_character_regions.append(character_regions)

    # Convert binary image to BGR for drawing
    display_image = cv2.cvtColor(
        binary_image,
        cv2.COLOR_GRAY2BGR
    )

    # Draw detected character regions
    for region in character_regions:

        x = region["x"]
        y = region["y"]
        width = region["width"]
        height = region["height"]

        cv2.rectangle(
            display_image,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            1
        )

    character_detection_images.append(display_image)

    print(
        f"Candidate P{index + 1}: "
        f"{len(character_regions)} "
        f"character-like regions detected"
    )

print("Character-like Region Analysis completed!")

# Save montage
save_candidate_montage(
    character_detection_images,
    OUTPUT_DIR,
    "20_character_detection"
)

# ==========================================
# CHARACTER ALIGNMENT ANALYSIS
# ==========================================

all_aligned_regions = []
alignment_detection_images = []

for index, character_regions in enumerate(
    all_character_regions
):

    aligned_regions = analyze_character_alignment(
        character_regions,
        min_characters=3,
        max_slope=0.6,
        alignment_tolerance=0.35
    )

    all_aligned_regions.append(aligned_regions)

    display_image = cv2.cvtColor(
        global_threshold_results[index],
        cv2.COLOR_GRAY2BGR
    )

    # Draw aligned character regions
    for region in aligned_regions:

        x = region["x"]
        y = region["y"]
        width = region["width"]
        height = region["height"]

        cv2.rectangle(
            display_image,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            1
        )

    alignment_detection_images.append(
        display_image
    )

    print(
        f"Candidate P{index + 1}: "
        f"Detected = {len(character_regions)}, "
        f"Aligned = {len(aligned_regions)}"
    )

print("Character Alignment Analysis completed!")

save_candidate_montage(
    alignment_detection_images,
    OUTPUT_DIR,
    "21_character_alignment"
)

# ==========================================
# FINAL PLATE LOCALIZATION
# ==========================================

best_index, candidate_scores = select_best_plate_candidate(
    all_aligned_regions,
    min_characters=3
)

# Print candidate scores
for index, score in enumerate(candidate_scores):

    print(f"Candidate P{index + 1}: Score = {score}")

# Create visualization image
final_localization_image = image.copy()

if best_index is not None:

    # Retrieve selected candidate
    best_candidate = plate_candidates[best_index]

    # Retrieve cropped plate
    final_plate_image = cropped_candidates[best_index]

    # Retrieve binary plate
    final_binary_plate = global_threshold_results[best_index]

    # Draw final bounding rectangle
    cv2.drawContours(
        final_localization_image,
        [best_candidate["box"]],
        -1,
        (0, 255, 0),
        4
    )

    x, y = best_candidate["box"][0]

    cv2.putText(
        final_localization_image,
        "License Plate",
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    # Save cropped license plate
    cv2.imwrite(
        str(get_output_path("23_final_plate.png")),
        final_plate_image
    )

    # Save binary license plate
    cv2.imwrite(
        str(get_output_path("24_binary_plate.png")),
        final_binary_plate
    )

    print("Plate Localization successful!")
    print(f"Selected Candidate: P{best_index + 1}")
    print(f"Candidate Score: {candidate_scores[best_index]}")

else:

    final_plate_image = None
    final_binary_plate = None

    print("Plate Localization Failed or Ambiguous!")

# Save final localization result
cv2.imwrite(
    str(get_output_path("22_final_plate_localization.png")),
    final_localization_image
)

# ==========================================
# CHARACTER THRESHOLDING OPTIMIZATION
# ==========================================

if final_plate_image is not None:

    optimized_binary_results = [
        final_binary_plate.copy()
    ]

    adaptive_parameters = [
        (31, -5),
        (31, -10),
        (31, -15)
    ]

    print("P1: Global Thresholding (T = 128)")

    for index, (block_size, c_value) in enumerate(
        adaptive_parameters,
        start=2
    ):

        binary_result = adaptive_thresholding(
            final_plate_image,
            block_size=block_size,
            c_value=c_value
        )

        optimized_binary_results.append(
            binary_result
        )

        print(
            f"P{index}: "
            f"Block Size = {block_size}, "
            f"C Value = {c_value}"
        )

    # Save comparison montage
    save_candidate_montage(
        optimized_binary_results,
        OUTPUT_DIR,
        "25_character_threshold_comparison",
        columns=2
    )

    print("Character Thresholding Comparison completed!")

else:

    print("No license plate available for optimization.")

# ==========================================
# INDIVIDUAL CHARACTER SEGMENTATION
# ==========================================

segmented_characters = []

if final_plate_image is not None:

    # Apply optimized adaptive thresholding
    optimized_binary_plate = adaptive_thresholding(
        final_plate_image,
        block_size=21,
        c_value=-10
    )

    # Segment individual characters
    segmented_characters, final_character_regions = (
        segment_individual_characters(
            optimized_binary_plate
        )
    )

    # Create visualization image
    character_segmentation_image = cv2.cvtColor(
        optimized_binary_plate,
        cv2.COLOR_GRAY2BGR
    )

    # Draw character bounding boxes
    for region in final_character_regions:

        x = region["x"]
        y = region["y"]
        width = region["width"]
        height = region["height"]

        cv2.rectangle(
            character_segmentation_image,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            1
        )

    # Save character segmentation result
    cv2.imwrite(
        str(get_output_path("26_character_segmentation.png")),
        character_segmentation_image
    )

    # Save individual characters as a montage
    save_candidate_montage(
        segmented_characters,
        OUTPUT_DIR,
        "27_segmented_characters",
        columns=4
    )

    print("Individual Character Segmentation completed!")

    print(
        "Total Segmented Characters:",
        len(segmented_characters)
    )

else:

    print("No license plate available for segmentation.")

# ==========================================
# SEGMENTATION QUALITY SCORING
# ==========================================

if final_plate_image is not None:

    quality_score = calculate_segmentation_quality(
        optimized_binary_plate,
        segmented_characters,
        final_character_regions
    )

    print("==========================================")

    print("SEGMENTATION QUALITY EVALUATION")

    print(
        "Total Characters:",
        len(segmented_characters)
    )

    print(
        f"Segmentation Quality Score: "
        f"{quality_score:.2f}/100"
    )

    print("==========================================")

# ==========================================
# AUTOMATIC THRESHOLD PARAMETER SELECTION
# ==========================================

from time import perf_counter

if final_plate_image is not None:

    start_time = perf_counter()

    best_threshold_result, ranked_results = (
        automatic_threshold_selection(
            final_plate_image
        )
    )

    processing_time = perf_counter() - start_time

    print("==========================================")
    print("AUTOMATIC THRESHOLD PARAMETER SELECTION")
    print("==========================================")

    # Display all ranked results
    for rank, result in enumerate(
        ranked_results,
        start=1
    ):

        print(
            f"Rank {rank:02d}: "
            f"{result['method']} | "
            f"{result['parameters']} | "
            f"Characters: {result['character_count']} | "
            f"Score: {result['quality_score']:.2f}"
        )

    if best_threshold_result is not None:

        print("==========================================")
        print("BEST THRESHOLDING RESULT")

        print(
            "Method:",
            best_threshold_result["method"]
        )

        print(
            "Parameters:",
            best_threshold_result["parameters"]
        )

        print(
            "Characters:",
            best_threshold_result["character_count"]
        )

        print(
            "Quality Score:",
            best_threshold_result["quality_score"]
        )

        print(
            f"Processing Time: "
            f"{processing_time:.4f} seconds"
        )

        print("==========================================")

        # Save top four binary results
        top_binary_results = [
            result["binary_image"]
            for result in ranked_results[:4]
        ]

        save_candidate_montage(
            top_binary_results,
            OUTPUT_DIR,
            "28_automatic_threshold_comparison",
            columns=2
        )

        # Save automatically selected characters
        save_candidate_montage(
            best_threshold_result["characters"],
            OUTPUT_DIR,
            "29_automatic_segmented_characters",
            columns=4
        )

    else:

        print("Automatic Threshold Selection Failed!")

else:

    print("No license plate available.")

# ==========================================
# AUTOMATIC CANNY PARAMETER SELECTION
# ==========================================

start_time = perf_counter()

best_canny_result, ranked_canny_results = (
    automatic_canny_selection(
        preprocessed_image
    )
)

canny_processing_time = (
    perf_counter() - start_time
)

print("==========================================")
print("AUTOMATIC CANNY PARAMETER SELECTION")
print("==========================================")

for rank, result in enumerate(
    ranked_canny_results,
    start=1
):

    print(
        f"Rank {rank}: "
        f"Canny ({result['low_threshold']}, "
        f"{result['high_threshold']}) | "
        f"Contours: {result['contour_count']} | "
        f"Candidates: {result['candidate_count']} | "
        f"Characters: {result['character_count']} | "
        f"Score: {result['quality_score']:.2f}"
    )

if best_canny_result is not None:

    print("==========================================")
    print("BEST CANNY RESULT")

    print(
        "Low Threshold:",
        best_canny_result["low_threshold"]
    )

    print(
        "High Threshold:",
        best_canny_result["high_threshold"]
    )

    print(
        "Characters:",
        best_canny_result["character_count"]
    )

    print(
        "Quality Score:",
        best_canny_result["quality_score"]
    )

    print(
        "Best Thresholding:",
        best_canny_result["threshold_result"]["method"]
    )

    print(
        "Thresholding Parameters:",
        best_canny_result["threshold_result"]["parameters"]
    )

    print(
        f"Processing Time: "
        f"{canny_processing_time:.4f} seconds"
    )

    # Draw final selected plate
    automatic_localization_image = image.copy()

    cv2.drawContours(
        automatic_localization_image,
        [best_canny_result["plate_candidate"]["box"]],
        -1,
        (0, 255, 0),
        4
    )

    cv2.imwrite(
        str(get_output_path("30_automatic_canny_localization.png")),
        automatic_localization_image
    )

    # Save final segmented characters
    save_candidate_montage(
        best_canny_result["threshold_result"]["characters"],
        OUTPUT_DIR,
        "31_automatic_canny_characters",
        columns=4
    )

else:

    print("Automatic Canny Selection Failed!")

print("==========================================")

# ==========================================
# AUTOMATIC MORPHOLOGICAL PARAMETER SELECTION
# ==========================================

start_time = perf_counter()

best_morphological_result, ranked_morphological_results = (
    automatic_morphological_selection(
        preprocessed_image
    )
)

morphological_processing_time = (
    perf_counter() - start_time
)

print("==========================================")
print("AUTOMATIC MORPHOLOGICAL PARAMETER SELECTION")
print("==========================================")

# Display all ranked combinations
for rank, result in enumerate(
    ranked_morphological_results,
    start=1
):

    print(
        f"Rank {rank:02d}: "
        f"Canny ({result['low_threshold']}, "
        f"{result['high_threshold']}) | "
        f"Kernel {result['kernel_width']}x"
        f"{result['kernel_height']} | "
        f"Contours: {result['contour_count']} | "
        f"Candidates: {result['candidate_count']} | "
        f"Characters: {result['character_count']} | "
        f"Score: {result['quality_score']:.2f}"
    )

if best_morphological_result is not None:

    best = best_morphological_result

    print("==========================================")
    print("BEST MORPHOLOGICAL RESULT")

    print(
        "Canny Parameters:",
        best["low_threshold"],
        best["high_threshold"]
    )

    print(
        f"Kernel Size: "
        f"{best['kernel_width']}x"
        f"{best['kernel_height']}"
    )

    print("Characters:", best["character_count"])

    print("Quality Score:", best["quality_score"])

    print(
        "Thresholding Method:",
        best["threshold_result"]["method"]
    )

    print(
        "Thresholding Parameters:",
        best["threshold_result"]["parameters"]
    )

    # Draw selected plate
    automatic_localization_image = image.copy()

    cv2.drawContours(
        automatic_localization_image,
        [best["plate_candidate"]["box"]],
        -1,
        (0, 255, 0),
        4
    )

    cv2.imwrite(
        str(
            get_output_path("32_automatic_morphological_localization.png")
        ),
        automatic_localization_image
    )

    # Save segmented characters
    save_candidate_montage(
        best["threshold_result"]["characters"],
        OUTPUT_DIR,
        "33_automatic_morphological_characters",
        columns=4
    )

else:

    print("Automatic Morphological Selection Failed!")

print(
    f"Processing Time: "
    f"{morphological_processing_time:.4f} seconds"
)

print("==========================================")

# ==========================================
# AUTOMATIC GEOMETRIC PARAMETER SELECTION
# ==========================================

start_time = perf_counter()

best_geometric_result, ranked_geometric_results = (
    automatic_geometric_selection(
        preprocessed_image
    )
)

geometric_processing_time = (
    perf_counter() - start_time
)

print("==========================================")
print("AUTOMATIC GEOMETRIC PARAMETER SELECTION")
print("==========================================")

print(
    "Total Combinations:",
    len(ranked_geometric_results)
)

# Display top 10 results only
for rank, result in enumerate(
    ranked_geometric_results[:10],
    start=1
):

    print(
        f"Rank {rank:02d}: "
        f"Canny ({result['low_threshold']}, "
        f"{result['high_threshold']}) | "
        f"Kernel {result['kernel_width']}x"
        f"{result['kernel_height']} | "
        f"Area: {result['min_area_ratio']} | "
        f"Aspect: {result['min_aspect_ratio']} | "
        f"Angle: {result['max_angle']} | "
        f"Characters: {result['character_count']} | "
        f"Score: {result['quality_score']:.2f}"
    )

if best_geometric_result is not None:

    best = best_geometric_result

    print("==========================================")
    print("BEST GEOMETRIC RESULT")

    print(
        "Canny Parameters:",
        best["low_threshold"],
        best["high_threshold"]
    )

    print(
        f"Kernel Size: "
        f"{best['kernel_width']}x"
        f"{best['kernel_height']}"
    )

    print(
        "Minimum Area Ratio:",
        best["min_area_ratio"]
    )

    print(
        "Minimum Aspect Ratio:",
        best["min_aspect_ratio"]
    )

    print(
        "Maximum Angle:",
        best["max_angle"]
    )

    print(
        "Characters:",
        best["character_count"]
    )

    print(
        "Quality Score:",
        best["quality_score"]
    )

    print(
        "Thresholding Method:",
        best["threshold_result"]["method"]
    )

    print(
        "Thresholding Parameters:",
        best["threshold_result"]["parameters"]
    )

    # Draw final selected plate
    automatic_localization_image = image.copy()

    cv2.drawContours(
        automatic_localization_image,
        [best["plate_candidate"]["box"]],
        -1,
        (0, 255, 0),
        4
    )

    cv2.imwrite(
        str(
            get_output_path("34_automatic_geometric_localization.png")
        ),
        automatic_localization_image
    )

    # Save segmented characters
    save_candidate_montage(
        best["threshold_result"]["characters"],
        OUTPUT_DIR,
        "35_automatic_geometric_characters",
        columns=4
    )

else:

    print("Automatic Geometric Selection Failed!")

print(
    f"Processing Time: "
    f"{geometric_processing_time:.4f} seconds"
)

print("==========================================")

# ==========================================
# AUTOMATIC IMAGE ENHANCEMENT SELECTION
# ==========================================

start_time = perf_counter()

best_enhancement_result, ranked_enhancement_results = (
    automatic_enhancement_selection(image)
)

enhancement_processing_time = (
    perf_counter() - start_time
)

print("==========================================")
print("AUTOMATIC IMAGE ENHANCEMENT SELECTION")
print("==========================================")

# Display ranked enhancement profiles
for rank, result in enumerate(
    ranked_enhancement_results,
    start=1
):

    print(
        f"Rank {rank}: "
        f"{result['profile']['name']} | "
        f"Characters: {result['character_count']} | "
        f"Score: {result['quality_score']:.2f} | "
        f"Time: {result['processing_time']:.4f}s"
    )

if best_enhancement_result is not None:

    profile = best_enhancement_result["profile"]

    best = best_enhancement_result["segmentation"]

    print("==========================================")
    print("BEST ENHANCEMENT RESULT")

    print("Profile:", profile["name"])

    print("Gaussian Kernel:", profile["ksize"])

    print("Gaussian Sigma:", profile["sigma"])

    print("Unsharp Amount:", profile["amount"])

    print(
        "HSV Equalization:",
        profile["hsv_equalization"]
    )

    print(
        "Canny Parameters:",
        best["low_threshold"],
        best["high_threshold"]
    )

    print(
        f"Closing Kernel: "
        f"{best['kernel_width']}x"
        f"{best['kernel_height']}"
    )

    print(
        "Thresholding Method:",
        best["threshold_result"]["method"]
    )

    print(
        "Thresholding Parameters:",
        best["threshold_result"]["parameters"]
    )

    print("Characters:", best["character_count"])

    print("Quality Score:", best["quality_score"])

    # Draw final selected plate
    automatic_localization_image = image.copy()

    cv2.drawContours(
        automatic_localization_image,
        [best["plate_candidate"]["box"]],
        -1,
        (0, 255, 0),
        4
    )

    cv2.imwrite(
        str(
            get_output_path("36_automatic_enhancement_localization.png")
        ),
        automatic_localization_image
    )

    # Save segmented characters
    save_candidate_montage(
        best["threshold_result"]["characters"],
        OUTPUT_DIR,
        "37_automatic_enhancement_characters",
        columns=4
    )

else:

    print("Automatic Enhancement Selection Failed!")

print(
    f"Total Processing Time: "
    f"{enhancement_processing_time:.4f} seconds"
)

print("==========================================")