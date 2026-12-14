from time import perf_counter

from modules.image_enhancement import (
    gaussian_smoothing,
    unsharp_masking
)

from modules.colour_image_processing import (
    hsv_histogram_equalization
)

from modules.image_segmentation import (
    automatic_geometric_selection_v2
)


# ==========================================
# AUTOMATIC IMAGE ENHANCEMENT SELECTION
# ==========================================

def automatic_enhancement_selection(image):

    enhancement_profiles = [
        {
            "name": "Default",
            "ksize": 3,
            "sigma": 1.0,
            "amount": 1.0,
            "hsv_equalization": True
        },
        {
            "name": "Stronger Smoothing",
            "ksize": 5,
            "sigma": 1.2,
            "amount": 1.0,
            "hsv_equalization": True
        },
        {
            "name": "Reduced Sharpening",
            "ksize": 3,
            "sigma": 1.0,
            "amount": 0.5,
            "hsv_equalization": True
        },
        {
            "name": "Without HSV Equalization",
            "ksize": 3,
            "sigma": 1.0,
            "amount": 1.0,
            "hsv_equalization": False
        }
    ]

    enhancement_results = []

    for profile in enhancement_profiles:

        start_time = perf_counter()

        # Step 1: Gaussian Smoothing
        smoothed_image = gaussian_smoothing(
            image,
            ksize=profile["ksize"],
            sigma=profile["sigma"]
        )

        # Step 2: Unsharp Masking
        sharpened_image = unsharp_masking(
            smoothed_image,
            amount=profile["amount"]
        )

        # Step 3: Optional HSV Equalization
        if profile["hsv_equalization"]:

            enhanced_image = hsv_histogram_equalization(
                sharpened_image
            )

        else:

            enhanced_image = sharpened_image

        # Step 4: Automatic Segmentation
        best_segmentation, _ = (
            automatic_geometric_selection_v2(
                enhanced_image
            )
        )

        processing_time = (
            perf_counter() - start_time
        )

        # Prepare result
        result = {
            "profile": profile,
            "segmentation": best_segmentation,
            "character_count": 0,
            "quality_score": 0.0,
            "processing_time": processing_time
        }

        if best_segmentation is not None:

            result["character_count"] = (
                best_segmentation["character_count"]
            )

            result["quality_score"] = (
                best_segmentation["quality_score"]
            )

        enhancement_results.append(result)

    # Rank enhancement profiles
    enhancement_results.sort(
        key=lambda result: result["quality_score"],
        reverse=True
    )

    # Check whether valid segmentation exists
    if (
        not enhancement_results
        or enhancement_results[0]["segmentation"] is None
    ):

        return None, enhancement_results

    return enhancement_results[0], enhancement_results