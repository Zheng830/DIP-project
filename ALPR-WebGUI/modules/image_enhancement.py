import cv2
import numpy as np

# SPATIAL DOMAIN IMAGE ENHANCEMENT

# Gaussian Smoothing
def gaussian_smoothing(image, ksize=3, sigma=1.0):

    gaussian_result = cv2.GaussianBlur(
        image,
        (ksize, ksize),
        sigmaX=sigma
    )

    return gaussian_result

# Unsharp Masking
def unsharp_masking(image, amount=1.0):

    blurred_image = cv2.GaussianBlur(
        image,
        (5, 5),
        1.0
    )

    unsharp_result = cv2.addWeighted(
        image, 1 + amount,
        blurred_image, -amount,
        0
    )

    return unsharp_result

# FREQUENCY DOMAIN IMAGE ENHANCEMENT

# FFT and Magnitude Spectrum
def compute_fft(image):

    if image.ndim == 3:
        grayscale_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    else:
        grayscale_image = image.copy()

    fft_result = np.fft.fft2(grayscale_image)

    fft_shifted = np.fft.fftshift(fft_result)

    magnitude_spectrum = np.log1p(
        np.abs(fft_shifted)
    )

    spectrum_normalized = cv2.normalize(
        magnitude_spectrum,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    spectrum_image = spectrum_normalized.astype(
        np.uint8
    )

    return fft_shifted, spectrum_image

# Gaussian Low-Pass Filter
def gaussian_lowpass_filter(fft_shifted, d0=50):

    rows, cols = fft_shifted.shape

    center_row = rows // 2
    center_col = cols // 2

    u, v = np.ogrid[:rows, :cols]

    distance_squared = (
        (u - center_row) ** 2
        + (v - center_col) ** 2
    )

    gaussian_lowpass_mask = np.exp(
        -distance_squared / (2 * d0 ** 2)
    )

    lowpass_filtered_fft = (
        fft_shifted * gaussian_lowpass_mask
    )

    lowpass_spatial = np.fft.ifft2(
        np.fft.ifftshift(lowpass_filtered_fft)
    )

    lowpass_real = np.real(lowpass_spatial)

    lowpass_result = np.clip(
        lowpass_real, 0, 255
    ).astype(np.uint8)

    return lowpass_result

# Gaussian High-Pass Filter
def gaussian_highpass_filter(fft_shifted, d0=50):

    rows, cols = fft_shifted.shape

    center_row = rows // 2
    center_col = cols // 2

    u, v = np.ogrid[:rows, :cols]

    distance_squared = (
        (u - center_row) ** 2
        + (v - center_col) ** 2
    )

    gaussian_highpass_mask = 1 - np.exp(
        -distance_squared / (2 * d0 ** 2)
    )

    highpass_filtered_fft = (
        fft_shifted * gaussian_highpass_mask
    )

    highpass_spatial = np.fft.ifft2(
        np.fft.ifftshift(highpass_filtered_fft)
    )

    highpass_real = np.real(highpass_spatial)

    highpass_normalized = cv2.normalize(
        highpass_real,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    highpass_result = highpass_normalized.astype(
        np.uint8
    )

    return highpass_result