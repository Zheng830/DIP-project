import cv2
import numpy as np

# ==========================================
# SPATIAL DOMAIN IMAGE ENHANCEMENT
# ==========================================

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

    # Create a blurred image
    blurred_image = cv2.GaussianBlur(
        image,
        (5, 5),
        1.0
    )

    # Apply Unsharp Masking
    unsharp_result = cv2.addWeighted(
        image, 1 + amount,
        blurred_image, -amount,
        0
    )

    return unsharp_result

# ==========================================
# FREQUENCY DOMAIN IMAGE ENHANCEMENT
# ==========================================

# FFT and Magnitude Spectrum
def compute_fft(image):

    # Convert image to grayscale
    if image.ndim == 3:
        grayscale_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    else:
        grayscale_image = image.copy()

    # Apply Fast Fourier Transform
    fft_result = np.fft.fft2(grayscale_image)

    # Shift low frequencies to the centre
    fft_shifted = np.fft.fftshift(fft_result)

    # Calculate Magnitude Spectrum
    magnitude_spectrum = np.log1p(
        np.abs(fft_shifted)
    )

    # Normalize Magnitude Spectrum to 0-255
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

    # Get image dimensions
    rows, cols = fft_shifted.shape

    # Determine the centre of frequency domain
    center_row = rows // 2
    center_col = cols // 2

    # Create frequency coordinate grids
    u, v = np.ogrid[:rows, :cols]

    # Calculate squared distance from the centre
    distance_squared = (
        (u - center_row) ** 2
        + (v - center_col) ** 2
    )

    # Create Gaussian Low-Pass Filter Mask
    gaussian_lowpass_mask = np.exp(
        -distance_squared / (2 * d0 ** 2)
    )

    # Apply filter in frequency domain
    lowpass_filtered_fft = (
        fft_shifted * gaussian_lowpass_mask
    )

    # Convert back to spatial domain
    lowpass_spatial = np.fft.ifft2(
        np.fft.ifftshift(lowpass_filtered_fft)
    )

    # Extract real values
    lowpass_real = np.real(lowpass_spatial)

    # Convert pixel values to 0-255
    lowpass_result = np.clip(
        lowpass_real, 0, 255
    ).astype(np.uint8)

    return lowpass_result

# Gaussian High-Pass Filter
def gaussian_highpass_filter(fft_shifted, d0=50):

    # Get image dimensions
    rows, cols = fft_shifted.shape

    # Determine the centre of frequency domain
    center_row = rows // 2
    center_col = cols // 2

    # Create frequency coordinate grids
    u, v = np.ogrid[:rows, :cols]

    # Calculate squared distance from the centre
    distance_squared = (
        (u - center_row) ** 2
        + (v - center_col) ** 2
    )

    # Create Gaussian High-Pass Filter Mask
    gaussian_highpass_mask = 1 - np.exp(
        -distance_squared / (2 * d0 ** 2)
    )

    # Apply filter in frequency domain
    highpass_filtered_fft = (
        fft_shifted * gaussian_highpass_mask
    )

    # Convert back to spatial domain
    highpass_spatial = np.fft.ifft2(
        np.fft.ifftshift(highpass_filtered_fft)
    )

    # Extract real values
    highpass_real = np.real(highpass_spatial)

    # Normalize pixel values to 0-255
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