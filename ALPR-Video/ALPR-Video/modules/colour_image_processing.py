import cv2
import numpy as np

# ==========================================
# COLOUR IMAGE PROCESSING
# ==========================================

# HSV Histogram Equalization
def hsv_histogram_equalization(image):

    # Convert BGR to HSV Colour Space
    hsv_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Extract HSV Channels
    h_channel, s_channel, v_channel = cv2.split(
        hsv_image
    )

    # Apply Histogram Equalization to V Channel
    enhanced_v_channel = cv2.equalizeHist(
        v_channel
    )

    # Merge HSV Channels
    enhanced_hsv_image = cv2.merge(
        (h_channel, s_channel, enhanced_v_channel)
    )

    # Convert Enhanced HSV Back to BGR
    enhanced_image = cv2.cvtColor(
        enhanced_hsv_image,
        cv2.COLOR_HSV2BGR
    )

    return enhanced_image