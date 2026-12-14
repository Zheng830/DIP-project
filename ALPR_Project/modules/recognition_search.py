import hashlib
from itertools import tee

import cv2
import math

from modules.image_segmentation import (
    SEGMENTATION_MODES,
    SPLIT_RADIUS_RATIOS,
    automatic_threshold_selection,
    segment_individual_characters,
    calculate_segmentation_quality,
    convert_to_grayscale,
    canny_edge_detection,
    morphological_closing,
    detect_contours,
    filter_plate_candidates,
    crop_plate_candidate
)

from modules.image_enhancement import (
    gaussian_smoothing,
    unsharp_masking
)

from modules.colour_image_processing import (
    hsv_histogram_equalization
)

# ==========================================
# MULTIPLE THRESHOLD CANDIDATES
# ==========================================

CROP_SOURCES = ("enhanced", "original")


def _options(values, allowed, name):
    if isinstance(values, str):
        values = (values,)
    options = tuple(dict.fromkeys(values))
    if not options or any(value not in allowed for value in options):
        raise ValueError(f"Invalid {name}. Choose from {allowed}.")
    return options


def _variants(segmentation_modes, split_radius_ratios):
    modes = _options(segmentation_modes, SEGMENTATION_MODES, "segmentation modes")
    variants = []
    for mode in modes:
        if mode == "split":
            ratios = _options(split_radius_ratios, SPLIT_RADIUS_RATIOS, "split radii")
            variants.extend((mode, ratio) for ratio in ratios)
        elif mode != "standard":
            variants.append((mode, None))
    return tuple(variants)


def iter_threshold_candidates(
    plate_image, threshold_mode="full", *, grayscale=None, crop_source="enhanced",
    segmentation_modes=("standard",), split_radius_ratios=SPLIT_RADIUS_RATIOS
):
    """Yield standard results first, then requested changes to the same masks."""
    variants = _variants(segmentation_modes, split_radius_ratios)
    if crop_source not in CROP_SOURCES:
        raise ValueError(f"Unknown crop source: {crop_source}")
    yield from _threshold_results(plate_image, grayscale, threshold_mode, crop_source, variants)


def _threshold_results(plate_image, grayscale, threshold_mode, source, variants):
    _, ranked = automatic_threshold_selection(
        plate_image if grayscale is None else grayscale, threshold_mode=threshold_mode
    )
    # Include masks with zero standard characters when trying alternatives.
    for mode, radius in (("standard", None), *variants):
        # Alternatives are not ranked by the standard score. For equal scores
        # use the same configuration order in full and partitioned searches.
        if mode != "standard" and (mode, radius) == variants[0]:
            ranked.sort(key=lambda r: _configuration_order(r["method"], r["parameters"]))
        for result in ranked:
            binary = result["binary_image"]
            if mode == "standard":
                characters = result["characters"]
                regions = result["regions"]
                score = result["quality_score"]
            else:
                characters, regions = segment_individual_characters(
                    binary, segmentation_mode=mode, split_radius_ratio=radius
                )
                if not characters or regions == result["regions"]:
                    continue
                score = calculate_segmentation_quality(binary, characters, regions)
            if not characters:
                continue
            yield {
                "crop_source": source,
                "segmentation_mode": mode,
                "split_radius_ratio": radius,
                "threshold_method": result["method"],
                "threshold_parameters": result["parameters"],
                "plate_image": plate_image,
                "binary_image": binary,
                "regions": regions,
                "characters": characters,
                "character_count": len(characters),
                "segmentation_score": score
            }


# ==========================================
# MULTIPLE PLATE CANDIDATES
# ==========================================

def _iter_plate_locations(image, min_area_ratio, max_area_ratio, upper_exclusive):

    grayscale = convert_to_grayscale(image)

    canny_parameters = [
        (30, 90),
        (50, 150),
        (70, 210)
    ]

    kernel_sizes = [
        (9, 3),
        (15, 5),
        (25, 7),
        (25, 15),
        (35, 9)
    ]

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

            contours = detect_contours(closing)

            candidates = filter_plate_candidates(
                contours,
                image.shape,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
                min_aspect_ratio=1.15,
                max_aspect_ratio=7.0,
                max_angle=60
            )

            for candidate in candidates:

                if (
                    upper_exclusive
                    and candidate["area_ratio"] >= max_area_ratio
                ):
                    continue

                yield {
                    "canny_parameters": (low, high),
                    "kernel_size": (kw, kh),
                    "plate_candidate": candidate
                }


def _crop_key(candidate):
    center, size, _ = candidate["rect"]
    return center, size, candidate["angle"]


def _crop_staged_plate(image, candidate):
    # An exact zero angle gives an identity warp. Keep the original
    # full-frame interpolation for every nonzero rotation.
    if candidate["angle"] != 0:
        return crop_plate_candidate(image, candidate)

    center, (width, height), _ = candidate["rect"]
    size = (max(1, round(max(width, height))), max(1, round(min(width, height))))
    return cv2.getRectSubPix(image, size, center)


def _iter_cropped_plates(
    image, locations, *, staged=False, original_image=None, crop_sources=("enhanced",)
):
    # One image, enhancement profile and area partition per cache.
    sources = _options(crop_sources, CROP_SOURCES, "crop sources")
    if "original" in sources and (
        original_image is None or original_image.shape[:2] != image.shape[:2]
    ):
        raise ValueError("Original and enhanced image dimensions must match.")
    crop_cache = {}
    for location in locations:
        candidate = location["plate_candidate"]
        geometry = _crop_key(candidate)
        for source_index, source in enumerate(sources):
            key = source, geometry
            if key not in crop_cache:
                frame = image if source == "enhanced" else original_image
                if staged:
                    crop = _crop_staged_plate(frame, candidate)
                    crop_cache[key] = (crop, convert_to_grayscale(crop))
                else:
                    crop_cache[key] = (crop_plate_candidate(frame, candidate), None)

            crop, gray = crop_cache[key]
            plate = {**location, "plate_image": crop, "crop_source": source}
            if staged:
                plate["_gray"] = gray
                if len(sources) > 1 and "_location_order" in location:
                    plate["_location_order"] = (*location["_location_order"], source_index)
            yield plate


def iter_plate_candidates(
    image,
    min_area_ratio=0.0004,
    max_area_ratio=0.05,
    upper_exclusive=False,
    *,
    original_image=None,
    crop_sources=("enhanced",)
):
    locations = _iter_plate_locations(
        image, min_area_ratio, max_area_ratio, upper_exclusive
    )
    yield from _iter_cropped_plates(
        image, locations, original_image=original_image, crop_sources=crop_sources
    )


# ==========================================
# MULTIPLE ENHANCEMENT CANDIDATES
# ==========================================

def iter_enhancement_candidates(image):

    profiles = [
        ("Default", 3, 1.0, 1.0, True),
        ("Stronger Smoothing", 5, 1.2, 1.0, True),
        ("Reduced Sharpening", 3, 1.0, 0.5, True),
        ("Without HSV Equalization", 3, 1.0, 1.0, False)
    ]

    for name, ksize, sigma, amount, use_hsv in profiles:

        smoothed = gaussian_smoothing(
            image,
            ksize=ksize,
            sigma=sigma
        )

        sharpened = unsharp_masking(
            smoothed,
            amount=amount
        )

        if use_hsv:

            enhanced = hsv_histogram_equalization(
                sharpened
            )

        else:

            enhanced = sharpened

        yield {
            "profile": name,
            "gaussian_kernel": ksize,
            "gaussian_sigma": sigma,
            "unsharp_amount": amount,
            "hsv_equalization": use_hsv,
            "enhanced_image": enhanced
        }

# ==========================================
# COMPLETE PARAMETER SEARCH
# ==========================================

def _profile_parameters(enhancement):
    return {
        "enhancement_profile": enhancement["profile"],
        "gaussian_kernel": enhancement["gaussian_kernel"],
        "gaussian_sigma": enhancement["gaussian_sigma"],
        "unsharp_amount": enhancement["unsharp_amount"],
        "hsv_equalization": enhancement["hsv_equalization"]
    }


def _iter_profile_candidates(parameters, plates, threshold_mode, variants=()):
    # One image/profile per call. Replay even empty entries, but don't exhaust
    # the alternative generators until the caller consumes them.
    threshold_cache = {}
    variant_order = {v: i for i, v in enumerate(variants, start=1)}
    for plate in plates:
        source = plate["crop_source"]
        key = (source, _crop_key(plate["plate_candidate"]), threshold_mode, variants)
        if key in threshold_cache:
            thresholds = threshold_cache[key]
            pending = None
        else:
            pending = threshold_cache[key] = []
            thresholds = _threshold_results(
                plate["plate_image"], plate.get("_gray"), threshold_mode, source, variants
            )
        for threshold in thresholds:
            if pending is not None:
                pending.append(threshold)
            result = {
                **parameters,
                "canny_parameters": plate["canny_parameters"],
                "kernel_size": plate["kernel_size"],
                "plate_candidate": plate["plate_candidate"],
                **threshold
            }
            if "_location_order" in plate:
                order = plate["_location_order"]
                if variants:
                    variant = threshold["segmentation_mode"], threshold["split_radius_ratio"]
                    order = (*order, variant_order.get(variant, 0))
                result["full_search_order"] = (*order, *_threshold_order(threshold))
            yield result


def iter_recognition_candidates(
    image,
    min_area_ratio=0.0004,
    threshold_mode="full",
    max_area_ratio=0.05,
    upper_exclusive=False,
    *,
    crop_sources=("enhanced",),
    segmentation_modes=("standard",),
    split_radius_ratios=SPLIT_RADIUS_RATIOS
):
    """Localize once per profile. Optional modes always retain standard results."""
    sources = _options(crop_sources, CROP_SOURCES, "crop sources")
    variants = _variants(segmentation_modes, split_radius_ratios)
    for enhancement in iter_enhancement_candidates(image):

        plates = iter_plate_candidates(
            enhancement["enhanced_image"],
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            upper_exclusive=upper_exclusive,
            original_image=image,
            crop_sources=sources
        )
        yield from _iter_profile_candidates(
            _profile_parameters(enhancement), plates, threshold_mode, variants
        )


def iter_plate_alternatives(
    image, candidate, threshold_mode="full", *, crop_sources=CROP_SOURCES,
    segmentation_modes=SEGMENTATION_MODES, split_radius_ratios=SPLIT_RADIUS_RATIOS
):
    """Revisit one enhanced candidate without enhancement or localization.

    Pass the same original frame. Keep the input standard candidate separately.
    Enhanced standard results are omitted, original standard results included.
    """
    if candidate["crop_source"] != "enhanced" or candidate["segmentation_mode"] != "standard":
        raise ValueError("Expected an enhanced standard candidate.")
    sources = _options(crop_sources, CROP_SOURCES, "crop sources")
    variants = _variants(segmentation_modes, split_radius_ratios)
    metadata = {key: candidate[key] for key in (
        "enhancement_profile", "gaussian_kernel", "gaussian_sigma", "unsharp_amount",
        "hsv_equalization", "canny_parameters", "kernel_size", "plate_candidate"
    )}
    for source in sources:
        if source == "enhanced":
            if not variants:
                continue
            crop = candidate["plate_image"]
        else:
            crop = _crop_staged_plate(image, candidate["plate_candidate"])
        for result in _threshold_results(
            crop, convert_to_grayscale(crop), threshold_mode, source, variants
        ):
            if source == "original" or result["segmentation_mode"] != "standard":
                yield {**metadata, **result}


# ==========================================
# SHARED MULTI-STAGE SEARCH
# ==========================================

def _threshold_order(result):
    return _configuration_order(result["threshold_method"], result["threshold_parameters"])


def _configuration_order(method, parameters):
    # Global ascending, Otsu, then Adaptive by increasing block size and decreasing C.
    if method == "Global":
        return (0, int(parameters.removeprefix("T=")))
    if method == "Otsu":
        return (1,)
    block, c = parameters.split(", ")
    return (2, int(block.removeprefix("Block=")), -int(c.removeprefix("C=")))


def segmentation_rank(candidate):
    """Key for max(): break staged ties in original Full Search order."""
    order = candidate.get("full_search_order", ())
    return (candidate["segmentation_score"], *(-index for index in order))


def _iter_stage_profiles(image, sources):
    for profile_index, enhancement in enumerate(iter_enhancement_candidates(image)):
        enhanced = enhancement["enhanced_image"]
        normal, small = [], []
        locations = _iter_plate_locations(enhanced, 0.0002, 0.05, False)
        for index, location in enumerate(locations):
            location["_location_order"] = (profile_index, index)
            if location["plate_candidate"]["area_ratio"] < 0.0004:
                small.append(location)
            else:
                normal.append(location)

        # The second iterator replays the same crops and grayscale arrays.
        # Small plates are only cropped when Extended Search is consumed.
        fast, supplementary = tee(_iter_cropped_plates(
            enhanced, normal, staged=True, original_image=image, crop_sources=sources
        ))
        extended = _iter_cropped_plates(
            enhanced, small, staged=True, original_image=image, crop_sources=sources
        )
        yield _profile_parameters(enhancement), (fast, supplementary, extended)


def _iter_stage(profiles, index, mode, variants):
    for parameters, groups in profiles:
        yield from _iter_profile_candidates(parameters, groups[index], mode, variants)


def iter_recognition_stages(
    image, *, crop_sources=("enhanced",), segmentation_modes=("standard",),
    split_radius_ratios=SPLIT_RADIUS_RATIOS
):
    """Yield (name, candidates) for one image. Consume each stream once.

    Candidates share arrays. Treat them as read-only and release the streams
    when finished. Use segmentation_rank for Full Search tie-breaking.
    """
    if image is None:
        raise ValueError("Invalid input image.")

    # Share localization once, without retaining edge maps or all binary masks.
    sources = _options(crop_sources, CROP_SOURCES, "crop sources")
    variants = _variants(segmentation_modes, split_radius_ratios)
    fast, supplementary, extended = tee(_iter_stage_profiles(image, sources), 3)
    yield "fast", _iter_stage(fast, 0, "reduced", variants)
    yield "supplementary", _iter_stage(supplementary, 1, "remaining", variants)
    yield "extended", _iter_stage(extended, 2, "full", variants)


# ==========================================
# CHARACTER SIGNATURE FOR DUPLICATE DETECTION
# ==========================================

def generate_character_signature(characters):

    signature = hashlib.sha256()

    signature.update(
        str(len(characters)).encode()
    )

    for character in characters:

        signature.update(
            str(character.shape).encode()
        )

        signature.update(
            str(character.dtype).encode()
        )

        signature.update(
            character.tobytes()
        )

    return signature.hexdigest()

# ==========================================
# RECOGNITION RESULT CACHING
# ==========================================

def iter_cached_recognition_results(image, recognize_function, **search_options):
    candidates = iter_recognition_candidates(image, **search_options)
    yield from _cached_results(candidates, recognize_function, {})


def iter_cached_recognition_stages(image, recognize_function, **search_options):
    """Share one signature cache across stages for a deterministic recognizer."""
    recognition_cache = {}
    for name, candidates in iter_recognition_stages(image, **search_options):
        yield name, _cached_results(candidates, recognize_function, recognition_cache)


def _cached_results(candidates, recognize_function, recognition_cache):
    for candidate in candidates:

        signature = generate_character_signature(
            candidate["characters"]
        )

        cache_hit = signature in recognition_cache

        if not cache_hit:

            recognition_cache[signature] = (
                recognize_function(
                    candidate["characters"]
                )
            )

        yield {
            **candidate,
            "character_signature": signature,
            "recognition_result": recognition_cache[signature],
            "cache_hit": cache_hit
        }

# ==========================================
# RECOGNITION-BASED BEST RESULT SELECTION
# ==========================================

def select_best_recognition_result(results):

    best_result = None
    best_rank = None

    for candidate in results:

        recognition = candidate["recognition_result"]

        if recognition is None:
            continue

        plate_number = recognition["plate_number"]

        confidence = float(recognition["confidence"])

        # Skip empty recognition results
        if not plate_number.strip():
            continue

        # Validate confidence range
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Recognition confidence must be between 0 and 1."
            )

        # Recognition confidence has higher priority
        rank = (confidence, *segmentation_rank(candidate))

        if best_rank is None or rank > best_rank:

            best_rank = rank
            best_result = candidate

    return best_result

# ==========================================
# COMPLETE AUTOMATIC RECOGNITION PIPELINE
# ==========================================

def automatic_recognition_search(image, recognize_function):

    if image is None:
        raise ValueError("Invalid input image.")

    results = iter_cached_recognition_results(
        image,
        recognize_function
    )

    best_result = select_best_recognition_result(
        results
    )

    return best_result

# ==========================================
# OPTIMIZED PLATE CROPPING
# ==========================================

def crop_plate_candidate_fast(image, candidate):

    center, (rect_w, rect_h), _ = candidate["rect"]

    angle = candidate["angle"]

    crop_width = max(
        1, int(round(max(rect_w, rect_h)))
    )

    crop_height = max(
        1, int(round(min(rect_w, rect_h)))
    )

    cx, cy = center

    # Calculate required output region
    left = math.floor(
        cx - (crop_width - 1) / 2
    ) - 1

    top = math.floor(
        cy - (crop_height - 1) / 2
    ) - 1

    right = math.ceil(
        cx + (crop_width - 1) / 2
    ) + 2

    bottom = math.ceil(
        cy + (crop_height - 1) / 2
    ) + 2

    image_height, image_width = image.shape[:2]

    # Use original method for boundary cases
    if (
        left < 0
        or top < 0
        or right > image_width
        or bottom > image_height
    ):

        return crop_plate_candidate(
            image, candidate
        )

    # Calculate rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # Adjust transformation to local coordinates
    rotation_matrix[0, 2] -= left
    rotation_matrix[1, 2] -= top

    # Transform only the required region
    rotated_region = cv2.warpAffine(
        image,
        rotation_matrix,
        (right - left, bottom - top)
    )

    # Extract final plate region
    cropped_plate = cv2.getRectSubPix(
        rotated_region,
        (crop_width, crop_height),
        (cx - left, cy - top)
    )

    return cropped_plate