"""
Main entry point for the ALPR application.

The original application routes are kept in alpr_application.py.
When this file is run directly, run_feature_gui registers the
feature-extraction endpoint and display on the same Flask app.
"""

from alpr_application import *

<<<<<<< HEAD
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
    automatic_threshold_selection,
    global_thresholding,
    otsu_thresholding,
    adaptive_thresholding,
    segment_individual_characters,
    calculate_segmentation_quality

)

from modules.recognition_search import (
    iter_recognition_candidates
)

from modules.image_pattern_recognition import (
    recognize_plate_image,
    log_plates_csv
)

from time import perf_counter

import csv

# ==========================================
# APPLICATION INITIALIZATION
# ==========================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
DATABASE_DIR = BASE_DIR / "database"

MAX_IMAGE_SIZE = 20 * 1024 * 1024

app.config["MAX_CONTENT_LENGTH"] = 21 * 1024 * 1024


# ==========================================
# MAIN PAGE
# ==========================================

@app.route("/")
def index():

    return render_template("index.html")


# ==========================================
# IMAGE ENCODING FOR GUI DISPLAY
# ==========================================

def encode_image(image):

    height, width = image.shape[:2]

    max_dimension = 1200

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        image = cv2.resize(
            image,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Image encoding failed.")

    encoded = base64.b64encode(buffer).decode("utf-8")

    return "data:image/png;base64," + encoded


# ==========================================
# READ UPLOADED IMAGE
# ==========================================

def read_uploaded_image():

    if "image" not in request.files:
        raise ValueError("No image was uploaded.")

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        raise ValueError("No image was selected.")

    file_data = uploaded_file.read()

    if not file_data:
        raise ValueError("The uploaded image is empty.")

    if len(file_data) > MAX_IMAGE_SIZE:
        raise ValueError("Image size must not exceed 20 MB.")

    image_array = np.frombuffer(
        file_data,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to decode uploaded image.")

    return image


# ==========================================
# IMAGE PREPROCESSING API
# ==========================================

@app.route("/api/preprocess", methods=["POST"])
def preprocess_image():

    try:

        image = read_uploaded_image()

        # Stage 1: Gaussian Smoothing

        smoothed = gaussian_smoothing(
            image,
            ksize=3,
            sigma=1.0
        )

        # Stage 2: Unsharp Masking

        sharpened = unsharp_masking(
            smoothed,
            amount=1.0
        )

        # Stage 3: HSV Histogram Equalization

        equalized = hsv_histogram_equalization(
            sharpened
        )

        # Stage 4: Grayscale Conversion

        grayscale = convert_to_grayscale(
            equalized
        )

        # Stage 5: Sobel Edge Detection

        sobel_x, sobel_y, sobel_magnitude = sobel_edge_detection(
            grayscale,
            ksize=3
        )

        # Stage 6: Canny Edge Detection

        canny_edges = canny_edge_detection(
            grayscale,
            low_threshold=50,
            high_threshold=150
        )

        # Stage 7: Morphological Closing

        closed_image = morphological_closing(
            canny_edges,
            kernel_width=25,
            kernel_height=15,
            iterations=1
        )

        # Stage 8: Contour Detection

        contours = detect_contours(closed_image)

        contour_image = equalized.copy()

        cv2.drawContours(
            contour_image,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        # Stage 9: Plate Candidate Filtering

        plate_candidates = filter_plate_candidates(
            contours,
            image.shape,
            min_area_ratio=0.0004,
            max_area_ratio=0.05,
            min_aspect_ratio=1.5,
            max_aspect_ratio=7.0,
            max_angle=45
        )

        candidate_image = equalized.copy()

        for index, candidate in enumerate(plate_candidates, start=1):

            box = np.asarray(
                candidate["box"],
                dtype=np.int32
            ).reshape(-1, 1, 2)

            cv2.polylines(
                candidate_image,
                [box],
                True,
                (0, 255, 0),
                3
            )

            x = int(box[:, 0, 0].min())
            y = int(box[:, 0, 1].min())

            cv2.putText(
                candidate_image,
                f"Candidate {index}",
                (max(0, x), max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Stage 10: Final Plate Localization

        best_candidate = None
        best_plate = None
        best_threshold_result = None
        best_candidate_index = None
        best_score = -1.0

        for index, candidate in enumerate(
            plate_candidates,
            start=1
        ):

            # Crop candidate region

            plate = crop_plate_candidate(
                equalized,
                candidate
            )

            if plate is None or plate.size == 0:
                continue

            # Evaluate thresholding and character segmentation

            threshold_result, ranked_results = (
                automatic_threshold_selection(plate)
            )

            if threshold_result is None:
                continue

            if threshold_result["character_count"] == 0:
                continue

            score = float(
                threshold_result["quality_score"]
            )

            # Select candidate with highest segmentation score

            if score > best_score:

                best_score = score

                best_candidate = candidate

                best_plate = plate

                best_threshold_result = threshold_result

                best_candidate_index = index


        # Visualize selected plate region

        localization_image = image.copy()

        if best_candidate is not None:

            box = np.asarray(
                best_candidate["box"],
                dtype=np.int32
            ).reshape(-1, 1, 2)

            cv2.polylines(
                localization_image,
                [box],
                True,
                (0, 255, 0),
                4
            )

            x = int(box[:, 0, 0].min())
            y = int(box[:, 0, 1].min())

            cv2.putText(
                localization_image,
                "Best Plate Candidate",
                (max(0, x), max(30, y - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Original image resolution

        height, width = image.shape[:2]

        return jsonify({

            "success": True,

            "width": width,
            "height": height,

            "contour_count": len(contours),
            "candidate_count": len(plate_candidates),

            "plate_found": best_candidate is not None,

            "best_candidate_index": best_candidate_index,

            "segmentation_score": (
                round(best_score, 2)
                if best_candidate is not None
                else None
            ),

            "parameters": {

                "gaussian_kernel": 3,
                "gaussian_sigma": 1.0,
                "unsharp_amount": 1.0,
                "hsv_equalization": True,

                "sobel_kernel": 3,

                "canny_low_threshold": 50,
                "canny_high_threshold": 150,

                "closing_kernel_width": 25,
                "closing_kernel_height": 15,
                "closing_iterations": 1,

                "min_area_ratio": 0.0004,
                "max_area_ratio": 0.05,
                "min_aspect_ratio": 1.5,
                "max_aspect_ratio": 7.0,
                "max_angle": 45

            },

            "images": {

                "original": encode_image(image),

                "gaussian": encode_image(smoothed),

                "unsharp": encode_image(sharpened),

                "hsv": encode_image(equalized),

                "grayscale": encode_image(grayscale),

                "sobel_x": encode_image(
                    cv2.convertScaleAbs(sobel_x)
                ),

                "sobel_y": encode_image(
                    cv2.convertScaleAbs(sobel_y)
                ),

                "sobel_magnitude": encode_image(
                    cv2.convertScaleAbs(sobel_magnitude)
                ),

                "canny": encode_image(canny_edges),

                "closing": encode_image(closed_image),

                "contours": encode_image(contour_image),

                "plate_candidates": encode_image(candidate_image),

                "plate_localization": encode_image(
                    localization_image
                ),

                "plate_crop": (
                    encode_image(best_plate)
                    if best_plate is not None
                    else None
                )

            }

        })

    except ValueError as error:

        return jsonify({

            "success": False,
            "error": str(error)

        }), 400

    except Exception:

        app.logger.exception("Image processing failed.")

        return jsonify({

            "success": False,
            "error": "Image processing failed. Check the server terminal."

        }), 500

# ==========================================
# MOBILE CAMERA PREVIEW
# ==========================================

@app.route("/api/scan", methods=["POST"])
def scan_frame():
    """Process one small viewfinder frame without retaining it on disk."""
    try:
        image = read_uploaded_image()
    except ValueError as error:
        return jsonify(success=False, error=str(error)), 400

    height, width = image.shape[:2]
    if width > 640 or height > 360:
        return jsonify(success=False, error="Preview exceeds 640 x 360 pixels."), 400

    start = perf_counter()
    # The guide asks the driver to center the plate close to the camera.
    # Only preview frames use this area range. Full uploads keep their defaults.
    candidates = iter_recognition_candidates(
        image, min_area_ratio=0.025, max_area_ratio=0.60, threshold_mode="reduced"
    )
    best = max(candidates, key=lambda result: result["segmentation_score"], default=None)
    payload = {
        "success": True,
        "plate_found": best is not None,
        "processing_time": round(perf_counter() - start, 4)
    }
    if best is not None:
        box = np.asarray(best["plate_candidate"]["box"]).reshape(4, 2)
        payload.update(
            box=(box / [width, height]).tolist(),
            plate_crop=encode_image(best["plate_image"]),
            binary_plate=encode_image(best["binary_image"]),
            characters=[encode_image(char) for char in best["characters"]]
        )
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


# ==========================================
# AUTOMATIC PROCESSING API
# ==========================================

@app.route("/api/automatic", methods=["POST"])
def automatic_processing():

    try:

        image = read_uploaded_image()

        start_time = perf_counter()

        # Search all available parameter combinations

        best_result = max(
            iter_recognition_candidates(image,min_area_ratio=0.0004,threshold_mode="reduced"),
            key=lambda result: result["segmentation_score"],
            default=None
        )

        processing_time = perf_counter() - start_time

        # No valid candidate

        if best_result is None:

            return jsonify({

                "success": True,
                "plate_found": False,

                "processing_time": round(
                    processing_time, 4
                ),

                "message": "No valid plate candidate found."

            })

        # Extract selected results

        best_candidate = best_result["plate_candidate"]

        best_plate = best_result["plate_image"]

        best_binary = best_result["binary_image"]

        characters = best_result["characters"]

        # Visualize plate localization

        localization_image = image.copy()

        box = np.asarray(
            best_candidate["box"],
            dtype=np.int32
        ).reshape(-1, 1, 2)

        cv2.polylines(
            localization_image,
            [box],
            True,
            (0, 255, 0),
            4
        )

        x = int(box[:, 0, 0].min())

        y = int(box[:, 0, 1].min())

        cv2.putText(
            localization_image,
            "Selected Plate Candidate",
            (max(0, x), max(30, y - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Return automatic processing results

        return jsonify({

            "success": True,

            "plate_found": True,

            "processing_time": round(
                processing_time, 4
            ),

            "character_count": len(characters),

            "segmentation_score": round(
                float(best_result["segmentation_score"]),
                2
            ),

            "parameters": {

                "enhancement_profile":
                    best_result["enhancement_profile"],

                "gaussian_kernel":
                    best_result["gaussian_kernel"],

                "gaussian_sigma":
                    best_result["gaussian_sigma"],

                "unsharp_amount":
                    best_result["unsharp_amount"],

                "hsv_equalization":
                    best_result["hsv_equalization"],

                "canny_parameters":
                    best_result["canny_parameters"],

                "closing_kernel":
                    best_result["kernel_size"],

                "threshold_method":
                    best_result["threshold_method"],

                "threshold_parameters":
                    best_result["threshold_parameters"]

            },

            "images": {

                "original":
                    encode_image(image),

                "plate_localization":
                    encode_image(localization_image),

                "plate_crop":
                    encode_image(best_plate),

                "binary_plate":
                    encode_image(best_binary)

            },

            "characters": [

                encode_image(character)

                for character in characters

            ]

        })

    except ValueError as error:

        return jsonify({

            "success": False,
            "error": str(error)

        }), 400

    except Exception:

        app.logger.exception(
            "Automatic processing failed."
        )

        return jsonify({

            "success": False,

            "error": "Automatic processing failed. Check the server terminal."

        }), 500

# ==========================================
# MANUAL PARAMETER VALIDATION
# ==========================================

def read_manual_parameter(name, default, data_type,
                          minimum, maximum):

    raw_value = request.form.get(name, default)

    try:

        value = data_type(raw_value)

    except (ValueError, TypeError):

        raise ValueError(
            f"Invalid value for {name}."
        )

    if not minimum <= value <= maximum:

        raise ValueError(
            f"{name} must be between "
            f"{minimum} and {maximum}."
        )

    return value

# ==========================================
# MANUAL PROCESSING API
# ==========================================

@app.route("/api/manual", methods=["POST"])
def manual_processing():

    try:

        image = read_uploaded_image()

        start_time = perf_counter()


        # ==================================
        # READ USER PARAMETERS
        # ==================================

        gaussian_kernel = read_manual_parameter(
            "gaussian_kernel", 3, int, 3, 9
        )

        gaussian_sigma = read_manual_parameter(
            "gaussian_sigma", 1.0, float, 0.1, 5
        )

        unsharp_amount = read_manual_parameter(
            "unsharp_amount", 1.0, float, 0, 3
        )

        hsv_value = request.form.get(
            "hsv_equalization", "true"
        ).lower()

        if hsv_value not in ["true", "false"]:
            raise ValueError("Invalid HSV setting.")

        hsv_equalization = hsv_value == "true"

        sobel_kernel = read_manual_parameter(
            "sobel_kernel", 3, int, 3, 7
        )

        canny_low = read_manual_parameter(
            "canny_low", 50, int, 0, 254
        )

        canny_high = read_manual_parameter(
            "canny_high", 150, int, 1, 255
        )

        closing_width = read_manual_parameter(
            "closing_width", 25, int, 1, 101
        )

        closing_height = read_manual_parameter(
            "closing_height", 15, int, 1, 101
        )

        closing_iterations = read_manual_parameter(
            "closing_iterations", 1, int, 1, 5
        )

        min_area = read_manual_parameter(
            "min_area", 0.0004, float, 0.0001, 1
        )

        max_area = read_manual_parameter(
            "max_area", 0.05, float, 0.0001, 1
        )

        min_aspect = read_manual_parameter(
            "min_aspect", 1.5, float, 1, 15
        )

        max_aspect = read_manual_parameter(
            "max_aspect", 7.0, float, 1, 15
        )

        max_angle = read_manual_parameter(
            "max_angle", 45, float, 0, 90
        )

        threshold_method = request.form.get(
            "threshold_method", "global"
        ).lower()

        candidate_index = read_manual_parameter(
            "candidate_index", 0, int, 0, 100000
        )


        # ==================================
        # PARAMETER VALIDATION
        # ==================================

        if gaussian_kernel % 2 == 0:

            raise ValueError(
                "Gaussian kernel must be odd."
            )

        if sobel_kernel % 2 == 0:

            raise ValueError(
                "Sobel kernel must be odd."
            )

        if canny_low >= canny_high:

            raise ValueError(
                "Canny low threshold must be smaller "
                "than high threshold."
            )

        if min_area >= max_area:

            raise ValueError(
                "Minimum area ratio must be smaller "
                "than maximum area ratio."
            )

        if min_aspect >= max_aspect:

            raise ValueError(
                "Minimum aspect ratio must be smaller "
                "than maximum aspect ratio."
            )

        if threshold_method not in [
            "global", "otsu", "adaptive"
        ]:

            raise ValueError(
                "Invalid thresholding method."
            )


        # ==================================
        # THRESHOLD PARAMETERS
        # ==================================

        global_value = 128
        adaptive_block = 21
        adaptive_c = -10

        if threshold_method == "global":

            global_value = read_manual_parameter(
                "global_threshold", 128, int, 0, 255
            )

        elif threshold_method == "adaptive":

            adaptive_block = read_manual_parameter(
                "adaptive_block", 21, int, 3, 101
            )

            adaptive_c = read_manual_parameter(
                "adaptive_c", -10, float, -50, 50
            )

            if adaptive_block % 2 == 0:

                raise ValueError(
                    "Adaptive block size must be odd."
                )


        # ==================================
        # IMAGE ENHANCEMENT
        # ==================================

        smoothed = gaussian_smoothing(
            image,
            ksize=gaussian_kernel,
            sigma=gaussian_sigma
        )

        sharpened = unsharp_masking(
            smoothed,
            amount=unsharp_amount
        )


        # ==================================
        # COLOUR IMAGE PROCESSING
        # ==================================

        if hsv_equalization:

            equalized = hsv_histogram_equalization(
                sharpened
            )

        else:

            equalized = sharpened.copy()


        # ==================================
        # GRAYSCALE CONVERSION
        # ==================================

        grayscale = convert_to_grayscale(
            equalized
        )


        # ==================================
        # EDGE DETECTION
        # ==================================

        sobel_x, sobel_y, sobel_magnitude = (
            sobel_edge_detection(
                grayscale,
                ksize=sobel_kernel
            )
        )

        canny_edges = canny_edge_detection(
            grayscale,
            low_threshold=canny_low,
            high_threshold=canny_high
        )


        # ==================================
        # MORPHOLOGICAL CLOSING
        # ==================================

        closed_image = morphological_closing(
            canny_edges,
            kernel_width=closing_width,
            kernel_height=closing_height,
            iterations=closing_iterations
        )


        # ==================================
        # CONTOUR DETECTION
        # ==================================

        contours = detect_contours(closed_image)

        contour_image = equalized.copy()

        cv2.drawContours(
            contour_image,
            contours,
            -1,
            (0, 255, 0),
            2
        )


        # ==================================
        # PLATE CANDIDATE FILTERING
        # ==================================

        plate_candidates = filter_plate_candidates(
            contours,
            image.shape,
            min_area_ratio=min_area,
            max_area_ratio=max_area,
            min_aspect_ratio=min_aspect,
            max_aspect_ratio=max_aspect,
            max_angle=max_angle
        )

        candidate_image = equalized.copy()

        for index, candidate in enumerate(
            plate_candidates, start=1
        ):

            box = np.asarray(
                candidate["box"],
                dtype=np.int32
            ).reshape(-1, 1, 2)

            cv2.polylines(
                candidate_image,
                [box],
                True,
                (0, 255, 0),
                3
            )

            x = int(box[:, 0, 0].min())
            y = int(box[:, 0, 1].min())

            cv2.putText(
                candidate_image,
                f"Candidate {index}",
                (max(0, x), max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


        # ==================================
        # CANDIDATE SELECTION
        # ==================================

        if candidate_index > len(plate_candidates):

            raise ValueError(
                "Selected candidate does not exist."
            )

        indexed_candidates = list(
            enumerate(plate_candidates, start=1)
        )

        if candidate_index != 0:

            indexed_candidates = [
                (candidate_index,
                 plate_candidates[candidate_index - 1])
            ]

        best_candidate = None
        best_candidate_index = None
        best_plate = None
        best_binary = None
        best_characters = []
        best_score = -1.0
        best_threshold_value = None


        # ==================================
        # PLATE CROPPING AND THRESHOLDING
        # ==================================

        for index, candidate in indexed_candidates:

            plate = crop_plate_candidate(
                equalized,
                candidate
            )

            if plate is None or plate.size == 0:

                continue

            plate_gray = convert_to_grayscale(plate)

            actual_threshold = None

            # Global Thresholding

            if threshold_method == "global":

                binary = global_thresholding(
                    plate_gray,
                    threshold=global_value
                )

                actual_threshold = global_value

            # Otsu Thresholding

            elif threshold_method == "otsu":

                actual_threshold, binary = (
                    otsu_thresholding(plate_gray)
                )

                actual_threshold = float(
                    actual_threshold
                )

            # Adaptive Thresholding

            else:

                binary = adaptive_thresholding(
                    plate_gray,
                    block_size=adaptive_block,
                    c_value=adaptive_c
                )


            # ==================================
            # CHARACTER SEGMENTATION
            # ==================================

            characters, regions = (
                segment_individual_characters(binary)
            )

            if len(characters) > 0:

                score = float(
                    calculate_segmentation_quality(
                        binary,
                        characters,
                        regions
                    )
                )

            else:

                score = 0.0


            # ==================================
            # SELECT BEST CANDIDATE
            # ==================================

            if score > best_score:

                best_score = score
                best_candidate = candidate
                best_candidate_index = index
                best_plate = plate
                best_binary = binary
                best_characters = characters

                best_threshold_value = (
                    actual_threshold
                )


        # ==================================
        # PLATE LOCALIZATION
        # ==================================

        localization_image = image.copy()

        if best_candidate is not None:

            box = np.asarray(
                best_candidate["box"],
                dtype=np.int32
            ).reshape(-1, 1, 2)

            cv2.polylines(
                localization_image,
                [box],
                True,
                (0, 255, 0),
                4
            )


        processing_time = (
            perf_counter() - start_time
        )


        # ==================================
        # RETURN PROCESSING RESULTS
        # ==================================

        return jsonify({

            "success": True,

            "plate_found": best_candidate is not None,

            "contour_count": len(contours),

            "candidate_count": len(plate_candidates),

            "best_candidate_index":
                best_candidate_index,

            "character_count": len(best_characters),

            "segmentation_score": (
                round(best_score, 2)
                if best_candidate is not None
                else None
            ),

            "processing_time": round(
                processing_time, 4
            ),

            "parameters": {

                "gaussian_kernel": gaussian_kernel,
                "gaussian_sigma": gaussian_sigma,
                "unsharp_amount": unsharp_amount,

                "hsv_equalization": hsv_equalization,

                "sobel_kernel": sobel_kernel,

                "canny_parameters": [
                    canny_low,
                    canny_high
                ],

                "closing_kernel": [
                    closing_width,
                    closing_height
                ],

                "closing_iterations":
                    closing_iterations,

                "min_area_ratio": min_area,
                "max_area_ratio": max_area,

                "min_aspect_ratio": min_aspect,
                "max_aspect_ratio": max_aspect,

                "max_angle": max_angle,

                "threshold_method": threshold_method,

                "threshold_value":
                    best_threshold_value,

                "adaptive_block": (
                    adaptive_block
                    if threshold_method == "adaptive"
                    else None
                ),

                "adaptive_c": (
                    adaptive_c
                    if threshold_method == "adaptive"
                    else None
                ),

                "candidate_index": candidate_index

            },

            "images": {

                "original":
                    encode_image(image),

                "gaussian":
                    encode_image(smoothed),

                "unsharp":
                    encode_image(sharpened),

                "hsv":
                    encode_image(equalized),

                "grayscale":
                    encode_image(grayscale),

                "sobel_x":
                    encode_image(
                        cv2.convertScaleAbs(sobel_x)
                    ),

                "sobel_y":
                    encode_image(
                        cv2.convertScaleAbs(sobel_y)
                    ),

                "sobel_magnitude":
                    encode_image(
                        cv2.convertScaleAbs(
                            sobel_magnitude
                        )
                    ),

                "canny":
                    encode_image(canny_edges),

                "closing":
                    encode_image(closed_image),

                "contours":
                    encode_image(contour_image),

                "plate_candidates":
                    encode_image(candidate_image),

                "plate_localization":
                    encode_image(localization_image),

                "plate_crop": (
                    encode_image(best_plate)
                    if best_plate is not None
                    else None
                ),

                "binary_plate": (
                    encode_image(best_binary)
                    if best_binary is not None
                    else None
                )

            },

            "characters": [

                encode_image(character)

                for character in best_characters

            ]

        })


    except ValueError as error:

        return jsonify({

            "success": False,
            "error": str(error)

        }), 400


    except Exception:

        app.logger.exception(
            "Manual processing failed."
        )

        return jsonify({

            "success": False,

            "error": (
                "Manual processing failed. "
                "Check the server terminal."
            )

        }), 500

# ==========================================
# MULTI-PLATE RECOGNITION API
# ==========================================

PLATE_LOG_PATH = OUTPUT_DIR / "plate_log.csv"


@app.route("/api/multiplate", methods=["POST"])
def multiplate_processing():

    try:

        image = read_uploaded_image()

        start_time = perf_counter()

        best = recognize_plate_image(
            image,
            threshold_mode="reduced"
        )

        processing_time = perf_counter() - start_time

        plates = []

        if best is not None:

            box = np.asarray(best["plate_candidate"]["box"]).reshape(-1, 2)
            x1, y1 = box.min(axis=0)
            x2, y2 = box.max(axis=0)
            recognition = best["recognition_result"]

            plates.append({
                "plate_number": recognition["plate_number"],
                "raw_text": recognition["raw_text"],
                "confidence": recognition["confidence"],
                "is_valid_format": recognition["is_valid_format"],
                "box": (float(x1), float(y1), float(x2), float(y2)),
                "character_count": recognition["character_count"],
                "characters": recognition["characters"]
            })

        image_name = request.files["image"].filename or "upload"

        log_plates_csv(image_name, plates, PLATE_LOG_PATH)

        annotated = image.copy()

        for index, plate in enumerate(plates, start=1):

            x1, y1, x2, y2 = (int(value) for value in plate["box"])

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 4)

            cv2.putText(
                annotated,
                plate["plate_number"],
                (x1, max(30, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                3
            )

        return jsonify({

            "success": True,

            "plate_count": len(plates),

            "processing_time": round(processing_time, 4),

            "annotated_image": encode_image(annotated),

            "plates": [

                {
                    "index": index,
                    "plate_number": plate["plate_number"],
                    "confidence": round(float(plate["confidence"]), 4),
                    "valid_format": bool(plate["is_valid_format"]),
                    "character_count": int(plate["character_count"]),
                    "box": [round(float(value), 1) for value in plate["box"]],
                    "characters": [
                        {
                            "character": item["character"],
                            "confidence": round(float(item["confidence"]), 4)
                        }
                        for item in plate["characters"]
                    ]
                }
                for index, plate in enumerate(plates, start=1)
            ]

        })

    except ValueError as error:

        return jsonify({

            "success": False,
            "error": str(error)

        }), 400

    except Exception:

        app.logger.exception("Multi-plate processing failed.")

        return jsonify({

            "success": False,
            "error": "Multi-plate processing failed. Check the server terminal."

        }), 500


@app.route("/api/multiplate/log", methods=["GET"])
def multiplate_log():

    if not PLATE_LOG_PATH.exists():
        return jsonify({"success": True, "rows": []})

    with PLATE_LOG_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    return jsonify({"success": True, "rows": rows[-50:][::-1]})


# ==========================================
# UPLOAD SIZE ERROR
# ==========================================

@app.errorhandler(413)
def image_too_large(error):

    return jsonify({

        "success": False,
        "error": "Uploaded file is too large."

    }), 413


# ==========================================
# RUN APPLICATION
# ==========================================
=======
>>>>>>> 7f5043a90c8a8046d1ffca9db7a363cfbd383dfb

if __name__ == "__main__":
    # Register the feature-extraction GUI on the existing Flask app.
    import run_feature_gui

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )