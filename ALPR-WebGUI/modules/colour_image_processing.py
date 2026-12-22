import cv2
import numpy as np

# COLOUR IMAGE PROCESSING

# HSV Histogram Equalization
def hsv_histogram_equalization(image):

    hsv_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    h_channel, s_channel, v_channel = cv2.split(
        hsv_image
    )

    enhanced_v_channel = cv2.equalizeHist(
        v_channel
    )

    enhanced_hsv_image = cv2.merge(
        (h_channel, s_channel, enhanced_v_channel)
    )

    enhanced_image = cv2.cvtColor(
        enhanced_hsv_image,
        cv2.COLOR_HSV2BGR
    )

    return enhanced_image