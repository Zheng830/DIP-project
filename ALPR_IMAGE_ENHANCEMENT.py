import cv2
import numpy as np
import tkinter as tk
import customtkinter as ctk

from tkinter import ttk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageOps


# ==========================================
# MAIN GUI SETUP & SHARED COMPONENTS
# ==========================================

# Main Window
root = tk.Tk()
root.title("ALPR Image Enhancement System")
root.geometry("1200x750")
root.configure(bg="#F3F6FA")


# Shared Magnifier Transparent Color
transparent_color = "#ff00ff"


# ------------------------------------------
# Main Notebook and Task Tabs
# ------------------------------------------

# Customize Notebook Tab Style
style = ttk.Style()


# Task Tab Background Style
style.configure(
    "Task.TFrame",
    background="#F3F6FA"
)

style.configure(
    "TNotebook.Tab",
    font=("Arial", 12, "bold"),
    padding=(15, 5)
)


# Create Notebook for three tasks
notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True)


# Create three tabs with customized background
task1_tab = ttk.Frame(notebook, style="Task.TFrame")
task2_tab = ttk.Frame(notebook, style="Task.TFrame")
task3_tab = ttk.Frame(notebook, style="Task.TFrame")

# Add tabs to Notebook
notebook.add(task1_tab, text="Task 1 - Spatial Enhancement")
notebook.add(task2_tab, text="Task 2 - Frequency Enhancement")
notebook.add(task3_tab, text="Task 3 - Colour Processing")

# ------------------------------------------
# Shared Circular Magnifier Windows
# ------------------------------------------

# Original Image Magnifier
zoom_window = tk.Toplevel(root)
zoom_window.overrideredirect(True)
zoom_window.geometry("160x160")

zoom_window.configure(bg=transparent_color)
zoom_window.wm_attributes("-transparentcolor", transparent_color)

# Magnifier placeholder
zoom_label = tk.Label(
    zoom_window,
    text="Magnifier",
    bg=transparent_color,
    font=("Arial", 12),
    borderwidth=0,
    highlightthickness=0
)
zoom_label.pack(fill="both", expand=True)

# Hide magnifier initially
zoom_window.withdraw()


# Gaussian Result Magnifier
gaussian_zoom_window = tk.Toplevel(root)
gaussian_zoom_window.overrideredirect(True)
gaussian_zoom_window.geometry("160x160")
gaussian_zoom_window.configure(bg=transparent_color)
gaussian_zoom_window.wm_attributes("-transparentcolor", transparent_color)

gaussian_zoom_label = tk.Label(
    gaussian_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
gaussian_zoom_label.pack(fill="both", expand=True)
gaussian_zoom_window.withdraw()


# Unsharp Result Magnifier 
unsharp_zoom_window = tk.Toplevel(root)
unsharp_zoom_window.overrideredirect(True)
unsharp_zoom_window.geometry("160x160")
unsharp_zoom_window.configure(bg=transparent_color)
unsharp_zoom_window.wm_attributes("-transparentcolor", transparent_color)

unsharp_zoom_label = tk.Label(
    unsharp_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
unsharp_zoom_label.pack(fill="both", expand=True)
unsharp_zoom_window.withdraw()


# ------------------------------------------
# Task 2 Circular Magnifier Windows
# ------------------------------------------

# Task 2 Original Image Magnifier
task2_original_zoom_window = tk.Toplevel(root)
task2_original_zoom_window.overrideredirect(True)
task2_original_zoom_window.geometry("160x160")
task2_original_zoom_window.configure(bg=transparent_color)
task2_original_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task2_original_zoom_label = tk.Label(
    task2_original_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task2_original_zoom_label.pack(fill="both", expand=True)
task2_original_zoom_window.withdraw()

# Task 2 Magnitude Spectrum Magnifier
task2_spectrum_zoom_window = tk.Toplevel(root)
task2_spectrum_zoom_window.overrideredirect(True)
task2_spectrum_zoom_window.geometry("160x160")
task2_spectrum_zoom_window.configure(bg=transparent_color)
task2_spectrum_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task2_spectrum_zoom_label = tk.Label(
    task2_spectrum_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task2_spectrum_zoom_label.pack(fill="both", expand=True)
task2_spectrum_zoom_window.withdraw()


# Task 2 Gaussian Low-Pass Magnifier
task2_lowpass_zoom_window = tk.Toplevel(root)
task2_lowpass_zoom_window.overrideredirect(True)
task2_lowpass_zoom_window.geometry("160x160")
task2_lowpass_zoom_window.configure(bg=transparent_color)
task2_lowpass_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task2_lowpass_zoom_label = tk.Label(
    task2_lowpass_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task2_lowpass_zoom_label.pack(fill="both", expand=True)
task2_lowpass_zoom_window.withdraw()


# Task 2 Gaussian High-Pass Magnifier
task2_highpass_zoom_window = tk.Toplevel(root)
task2_highpass_zoom_window.overrideredirect(True)
task2_highpass_zoom_window.geometry("160x160")
task2_highpass_zoom_window.configure(bg=transparent_color)
task2_highpass_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task2_highpass_zoom_label = tk.Label(
    task2_highpass_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task2_highpass_zoom_label.pack(fill="both", expand=True)
task2_highpass_zoom_window.withdraw()


# ------------------------------------------
# Task 3 Circular Magnifier Windows
# ------------------------------------------

# Task 3 Original RGB Image Magnifier
task3_original_zoom_window = tk.Toplevel(root)
task3_original_zoom_window.overrideredirect(True)
task3_original_zoom_window.geometry("160x160")
task3_original_zoom_window.configure(bg=transparent_color)
task3_original_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task3_original_zoom_label = tk.Label(
    task3_original_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task3_original_zoom_label.pack(fill="both", expand=True)
task3_original_zoom_window.withdraw()


# Task 3 he Enhanced Image Magnifier
task3_he_zoom_window = tk.Toplevel(root)
task3_he_zoom_window.overrideredirect(True)
task3_he_zoom_window.geometry("160x160")
task3_he_zoom_window.configure(bg=transparent_color)
task3_he_zoom_window.wm_attributes("-transparentcolor", transparent_color)

task3_he_zoom_label = tk.Label(
    task3_he_zoom_window,
    bg=transparent_color,
    borderwidth=0,
    highlightthickness=0
)
task3_he_zoom_label.pack(fill="both", expand=True)
task3_he_zoom_window.withdraw()


# ------------------------------------------
# Shared Circular Magnifier Functions
# ------------------------------------------

magnifier_active = False

# Start Task 1 Magnifiers
def start_magnifier(event):
    global magnifier_active

    if magnifier_active:
        return

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Update magnifier images and positions before showing
    move_magnifier(event)

    magnifier_active = True

    # Always show Original Image magnifier
    zoom_window.deiconify()

    # Show Gaussian magnifier only after processing
    if "gaussian_image" in globals():
        gaussian_zoom_window.deiconify()

    # Show Unsharp magnifier only after processing
    if "unsharp_image" in globals():
        unsharp_zoom_window.deiconify()

    print("Task 1 magnifiers started!")


# Update Magnified Images and Positions
def move_magnifier(event):

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Use the image that the user is currently clicking
    current_label = event.widget

    # Check whether the label contains a valid image
    if not hasattr(current_label, "image") or current_label.image is None:
        return

    preview_width = current_label.image.width()
    preview_height = current_label.image.height()


    
    # Get original image dimensions
    original_width, original_height = original_image.size

    # Convert mouse position to original image coordinates
    x = int(event.x * original_width / preview_width)
    y = int(event.y * original_height / preview_height)

    # Keep coordinates within image boundaries
    x = max(0, min(x, original_width - 1))
    y = max(0, min(y, original_height - 1))

    print("Original Image Coordinates:", x, y)


    # Define adaptive crop size
    crop_size = min(80, original_width, original_height)
    half_size = crop_size // 2

    # Keep crop region square, even near image edges
    left = max(0, min(x - half_size, original_width - crop_size))
    top = max(0, min(y - half_size, original_height - crop_size))

    right = left + crop_size
    bottom = top + crop_size

    # Crop image around mouse position
    cropped_image = original_image.crop(
        (left, top, right, bottom)
    )

    print("Cropped Region Size:", cropped_image.size)

    # Set magnification factor
    zoom_factor = 2

    # Calculate enlarged image dimensions
    zoom_width = 160
    zoom_height = 160

    # Enlarge cropped image
    magnified_image = cropped_image.resize(
        (zoom_width, zoom_height),
        Image.Resampling.BICUBIC
    )

    # Create a circular mask
    mask = Image.new("L", magnified_image.size, 0)

    draw = ImageDraw.Draw(mask)

    draw.ellipse(
        (0, 0, zoom_width - 1, zoom_height - 1),
        fill=255
    )

    # Apply circular transparency
    magnified_image = magnified_image.convert("RGBA")
    magnified_image.putalpha(mask)


    print("Magnified Image Size:", magnified_image.size)


    # Convert magnified image to Tkinter format
    zoom_photo = ImageTk.PhotoImage(magnified_image)

    # Display magnified image
    zoom_label.config(image=zoom_photo, text="")
    zoom_label.image = zoom_photo


    # Display corresponding Gaussian image in magnifier
    if "gaussian_image" in globals():
        gaussian_crop = gaussian_image.crop(
            (left, top, right, bottom)
        )

        gaussian_zoom = gaussian_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        gaussian_zoom = gaussian_zoom.convert("RGBA")
        gaussian_zoom.putalpha(mask)

        gaussian_photo = ImageTk.PhotoImage(gaussian_zoom)

        gaussian_zoom_label.config(image=gaussian_photo)
        gaussian_zoom_label.image = gaussian_photo


    # Display corresponding Unsharp image in magnifier
    if "unsharp_image" in globals():
        unsharp_crop = unsharp_image.crop(
            (left, top, right, bottom)
        )

        unsharp_zoom = unsharp_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        unsharp_zoom = unsharp_zoom.convert("RGBA")
        unsharp_zoom.putalpha(mask)

        unsharp_photo = ImageTk.PhotoImage(unsharp_zoom)

        unsharp_zoom_label.config(image=unsharp_photo)
        unsharp_zoom_label.image = unsharp_photo



    # Fixed positions for three circular magnifiers
    magnifier_size = 160

    image_labels = [original_label, gaussian_label, unsharp_label]
    magnifier_windows = [zoom_window, gaussian_zoom_window, unsharp_zoom_window]

    for label, window in zip(image_labels, magnifier_windows):

        # Position magnifier near the top-right corner of each image
        x_pos = label.winfo_rootx() + label.winfo_width() - 80
        y_pos = label.winfo_rooty() - 30

        # Keep the magnifier inside the screen
        x_pos = max(10, min(x_pos, root.winfo_screenwidth() - magnifier_size - 10))
        y_pos = max(10, y_pos)

        window.geometry(f"160x160+{x_pos}+{y_pos}")


# Stop Magnifiers
def stop_magnifier(event):
    global magnifier_active

    magnifier_active = False

    zoom_window.withdraw()
    gaussian_zoom_window.withdraw()
    unsharp_zoom_window.withdraw()

    print("All magnifiers stopped")

# ------------------------------------------
# Task 2 Circular Magnifier Functions
# ------------------------------------------

# Task 2 Magnifier State
task2_magnifier_active = False

# Start Task 2 Magnifiers
def start_task2_magnifier(event):
    global task2_magnifier_active

    # Prevent repeated activation
    if task2_magnifier_active:
        return

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Update magnifier images and positions before showing
    move_task2_magnifier(event)

    task2_magnifier_active = True

    # Always show Original Image magnifier
    task2_original_zoom_window.deiconify()

    # Show processed magnifiers only when results exist
    if "task2_spectrum_image" in globals():
        task2_spectrum_zoom_window.deiconify()

    if "task2_lowpass_image" in globals():
        task2_lowpass_zoom_window.deiconify()

    if "task2_highpass_image" in globals():
        task2_highpass_zoom_window.deiconify()

    print("Task 2 magnifiers started!")

# Stop Task 2 Magnifiers
def stop_task2_magnifier(event):
    global task2_magnifier_active

    # Reset magnifier state
    task2_magnifier_active = False

    # Hide all four Task 2 magnifiers
    task2_original_zoom_window.withdraw()
    task2_spectrum_zoom_window.withdraw()
    task2_lowpass_zoom_window.withdraw()
    task2_highpass_zoom_window.withdraw()

    print("Task 2 magnifiers stopped!")

# Update Task 2 Magnifiers
def move_task2_magnifier(event):

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Get the image label currently being clicked
    current_label = event.widget

    # Check whether the label contains an image
    if not hasattr(current_label, "image") or current_label.image is None:
        return

    # Get displayed image dimensions
    preview_width = current_label.image.width()
    preview_height = current_label.image.height()

    # Get original image dimensions
    original_width, original_height = original_image.size

    # Convert mouse position to original image coordinates
    x = int(event.x * original_width / preview_width)
    y = int(event.y * original_height / preview_height)

    # Keep coordinates within image boundaries
    x = max(0, min(x, original_width - 1))
    y = max(0, min(y, original_height - 1))

    print("Task 2 Image Coordinates:", x, y)

    # Define crop size
    crop_size = 80
    half_size = crop_size // 2

    # Keep crop region square, even near image edges
    left = max(0, min(x - half_size, original_width - crop_size))
    top = max(0, min(y - half_size, original_height - crop_size))

    right = left + crop_size
    bottom = top + crop_size

    print("Task 2 Crop Region:", left, top, right, bottom)

    # Crop Original Image
    cropped_image = original_image.crop(
        (left, top, right, bottom)
    )

    # Set magnification factor
    zoom_factor = 2

    # Calculate enlarged image dimensions
    zoom_width = 160
    zoom_height = 160

    # Enlarge cropped image
    magnified_image = cropped_image.resize(
        (zoom_width, zoom_height),
        Image.Resampling.BICUBIC
    )

    print("Task 2 Magnified Image Size:", magnified_image.size)

    # Create a circular mask
    mask = Image.new("L", magnified_image.size, 0)

    draw = ImageDraw.Draw(mask)

    draw.ellipse(
        (0, 0, zoom_width - 1, zoom_height - 1),
        fill=255
    )

    # Apply circular transparency
    magnified_image = magnified_image.convert("RGBA")
    magnified_image.putalpha(mask)

    print("Task 2 Circular Mask applied!")


    # Convert magnified image to Tkinter format
    task2_zoom_photo = ImageTk.PhotoImage(magnified_image)

    # Display Original Image in Task 2 Magnifier
    task2_original_zoom_label.config(
        image=task2_zoom_photo,
        text=""
    )
    task2_original_zoom_label.image = task2_zoom_photo

    print("Task 2 Original Magnifier Image updated!")

    # Display corresponding Magnitude Spectrum in magnifier
    if "task2_spectrum_image" in globals():

        # Crop the same region as Original Image
        spectrum_crop = task2_spectrum_image.crop(
            (left, top, right, bottom)
        )

        # Enlarge cropped spectrum
        spectrum_zoom = spectrum_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        # Apply the same circular mask
        spectrum_zoom = spectrum_zoom.convert("RGBA")
        spectrum_zoom.putalpha(mask)

        # Convert to Tkinter image
        spectrum_photo = ImageTk.PhotoImage(spectrum_zoom)

        # Display Magnitude Spectrum Magnifier
        task2_spectrum_zoom_label.config(image=spectrum_photo)
        task2_spectrum_zoom_label.image = spectrum_photo

    # Fixed positions for four Task 2 circular magnifiers
    magnifier_size = 160

    image_labels = [
        task2_original_label,
        task2_spectrum_label,
        task2_lowpass_label,
        task2_highpass_label
    ]

    magnifier_windows = [
        task2_original_zoom_window,
        task2_spectrum_zoom_window,
        task2_lowpass_zoom_window,
        task2_highpass_zoom_window
    ]

    for label, window in zip(image_labels, magnifier_windows):

        # Position magnifier near the top-right corner of each image
        x_pos = label.winfo_rootx() + label.winfo_width() - 80
        y_pos = label.winfo_rooty() - 30

        # Keep magnifier inside the screen
        x_pos = max(
            10,
            min(x_pos, root.winfo_screenwidth() - magnifier_size - 10)
        )
        y_pos = max(10, y_pos)

        window.geometry(f"160x160+{x_pos}+{y_pos}")


    # Display corresponding Gaussian Low-Pass image in magnifier
    if "task2_lowpass_image" in globals():

        # Crop the same region as Original Image
        lowpass_crop = task2_lowpass_image.crop(
            (left, top, right, bottom)
        )

        # Enlarge cropped Low-Pass image
        lowpass_zoom = lowpass_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        # Apply the same circular mask
        lowpass_zoom = lowpass_zoom.convert("RGBA")
        lowpass_zoom.putalpha(mask)

        # Convert to Tkinter image
        lowpass_photo = ImageTk.PhotoImage(lowpass_zoom)

        # Display Gaussian Low-Pass Magnifier
        task2_lowpass_zoom_label.config(image=lowpass_photo)
        task2_lowpass_zoom_label.image = lowpass_photo


    # Display corresponding Gaussian High-Pass image in magnifier
    if "task2_highpass_image" in globals():

        # Crop the same region as Original Image
        highpass_crop = task2_highpass_image.crop(
            (left, top, right, bottom)
        )

        # Enlarge cropped High-Pass image
        highpass_zoom = highpass_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        # Apply the same circular mask
        highpass_zoom = highpass_zoom.convert("RGBA")
        highpass_zoom.putalpha(mask)

        # Convert to Tkinter image
        highpass_photo = ImageTk.PhotoImage(highpass_zoom)

        # Display Gaussian High-Pass Magnifier
        task2_highpass_zoom_label.config(image=highpass_photo)
        task2_highpass_zoom_label.image = highpass_photo

# ------------------------------------------
# Task 3 Circular Magnifier Functions
# ------------------------------------------

# Task 3 Magnifier State
task3_magnifier_active = False

# Start Task 3 Magnifiers
def start_task3_magnifier(event):
    global task3_magnifier_active

    # Prevent repeated activation
    if task3_magnifier_active:
        return

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Update magnifier images and positions before showing
    move_task3_magnifier(event)

    task3_magnifier_active = True

    # Always show Original RGB magnifier
    task3_original_zoom_window.deiconify()

    # Show he magnifier only after processing
    if "he_image" in globals():
        task3_he_zoom_window.deiconify()

    print("Task 3 magnifiers started!")


# Stop Task 3 Magnifiers
def stop_task3_magnifier(event):
    global task3_magnifier_active

    # Reset magnifier state
    task3_magnifier_active = False

    # Hide both Task 3 magnifiers
    task3_original_zoom_window.withdraw()
    task3_he_zoom_window.withdraw()

    print("Task 3 magnifiers stopped!")

# Update Task 3 Magnifiers
def move_task3_magnifier(event):

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        return

    # Get the image label currently being clicked
    current_label = event.widget

    # Check whether the label contains an image
    if not hasattr(current_label, "image") or current_label.image is None:
        return

    # Get displayed image dimensions
    preview_width = current_label.image.width()
    preview_height = current_label.image.height()

    # Get original image dimensions
    original_width, original_height = original_image.size

    # Convert mouse position to original image coordinates
    x = int(event.x * original_width / preview_width)
    y = int(event.y * original_height / preview_height)

    # Keep coordinates within image boundaries
    x = max(0, min(x, original_width - 1))
    y = max(0, min(y, original_height - 1))

    print("Task 3 Image Coordinates:", x, y)

    # Define crop size
    crop_size = 80
    half_size = crop_size // 2

    # Keep crop region square, even near image edges
    left = max(0, min(x - half_size, original_width - crop_size))
    top = max(0, min(y - half_size, original_height - crop_size))

    right = left + crop_size
    bottom = top + crop_size

    print("Task 3 Crop Region:", left, top, right, bottom)

    # Crop Original RGB Image
    cropped_image = original_image.convert("RGB").crop(
        (left, top, right, bottom)
    )

    # Set magnification factor
    zoom_factor = 2

    # Calculate enlarged image dimensions
    zoom_width = 160
    zoom_height = 160

    # Enlarge cropped image
    magnified_image = cropped_image.resize(
        (zoom_width, zoom_height),
        Image.Resampling.BICUBIC
    )

    print("Task 3 Magnified Image Size:", magnified_image.size)


    # Create a circular mask
    mask = Image.new("L", magnified_image.size, 0)

    draw = ImageDraw.Draw(mask)

    draw.ellipse(
        (0, 0, zoom_width - 1, zoom_height - 1),
        fill=255
    )

    # Apply circular transparency
    magnified_image = magnified_image.convert("RGBA")
    magnified_image.putalpha(mask)

    print("Task 3 Circular Mask applied!")

    # Convert magnified image to Tkinter format
    task3_zoom_photo = ImageTk.PhotoImage(magnified_image)

    # Display Original RGB Image in Task 3 Magnifier
    task3_original_zoom_label.config(
        image=task3_zoom_photo,
        text=""
    )
    task3_original_zoom_label.image = task3_zoom_photo

    print("Task 3 Original RGB Magnifier Image updated!")

    
    # Display corresponding he Enhanced Image in magnifier
    if "he_image" in globals():

        # Crop the same region as Original RGB Image
        he_crop = he_image.crop(
            (left, top, right, bottom)
        )

        # Enlarge cropped he image
        he_zoom = he_crop.resize(
            (zoom_width, zoom_height),
            Image.Resampling.BICUBIC
        )

        # Apply the same circular mask
        he_zoom = he_zoom.convert("RGBA")
        he_zoom.putalpha(mask)

        # Convert to Tkinter image
        he_photo = ImageTk.PhotoImage(he_zoom)

        # Display he Enhanced Magnifier
        task3_he_zoom_label.config(image=he_photo)
        task3_he_zoom_label.image = he_photo


    # Fixed positions for two Task 3 circular magnifiers
    magnifier_size = 160

    image_labels = [
        task3_original_label,
        task3_he_label
    ]

    magnifier_windows = [
        task3_original_zoom_window,
        task3_he_zoom_window
    ]

    for label, window in zip(image_labels, magnifier_windows):

        # Position magnifier near the top-right corner of each image
        x_pos = label.winfo_rootx() + label.winfo_width() - 80
        y_pos = label.winfo_rooty() - 30

        # Keep magnifier inside the screen
        x_pos = max(
            10,
            min(x_pos, root.winfo_screenwidth() - magnifier_size - 10)
        )
        y_pos = max(10, y_pos)

        window.geometry(f"160x160+{x_pos}+{y_pos}")



# ==========================================
# 4x4 PIXEL PATCH SELECTION
# ==========================================

patch_selection_mode = False


def begin_patch_selection():
    global patch_selection_mode

    if "original_image" not in globals():
        messagebox.showwarning(
            "No Image",
            "Please upload an image first."
        )
        return

    if original_image.width < 4 or original_image.height < 4:
        messagebox.showerror(
            "Invalid Image",
            "Image must be at least 4x4 pixels."
        )
        return

    stop_magnifier(None)

    patch_selection_mode = True

    original_label.config(cursor="crosshair")

    patch_status_label.config(
        text="Click on the Original Image to select a 4x4 patch."
    )


def reset_patch_selection():
    global patch_selection_mode

    patch_selection_mode = False

    original_label.config(cursor="arrow")

    patch_status_label.config(
        text="Select 4x4 original pixels for manual calculation."
    )


def handle_original_image_click(event):
    global patch_selection_mode

    # Keep the original magnifier working normally
    if not patch_selection_mode:
        start_magnifier(event)
        return

    if "original_image" not in globals():
        reset_patch_selection()
        return

    # Original image dimensions
    original_width, original_height = original_image.size

    # Displayed preview dimensions
    preview_width = original_label.image.width()
    preview_height = original_label.image.height()

    # Account for the image position inside the Label
    offset_x = (
        original_label.winfo_width() - preview_width
    ) // 2

    offset_y = (
        original_label.winfo_height() - preview_height
    ) // 2

    mouse_x = event.x - offset_x
    mouse_y = event.y - offset_y

    # Check whether the click is inside the photo
    if not (
        0 <= mouse_x < preview_width
        and 0 <= mouse_y < preview_height
    ):
        patch_status_label.config(
            text="Please click inside the Original Image."
        )
        return

    # Convert preview coordinates to ORIGINAL image coordinates
    x = int(mouse_x * original_width / preview_width)
    y = int(mouse_y * original_height / preview_height)

    # Make sure all 4x4 pixels stay inside image boundaries
    x = max(0, min(x, original_width - 4))
    y = max(0, min(y, original_height - 4))

    # Convert ORIGINAL image to grayscale
    gray_image = original_image.convert("L")

    # Extract exactly 4x4 original grayscale pixels
    # No resizing and no padding
    patch = np.array(
        gray_image.crop((x, y, x + 4, y + 4)),
        dtype=np.uint8
    )

    # Print the results in VS Code Terminal
    print("\n===== 4x4 PIXEL PATCH =====")
    print(f"Original Image Size: {original_width} x {original_height}")
    print(f"Starting Position: x={x}, y={y}")
    print("Grayscale Pixel Matrix:")
    print(patch)
    print("===========================\n")

    # Stop selection mode
    reset_patch_selection()

    patch_status_label.config(
        text=f"Selected 4x4 Patch: x={x}, y={y}"
    )

    # Mark the selected location on the PREVIEW ONLY
    display_image = original_image.convert("RGB")
    display_image.thumbnail((350, 400))

    mark_x = int(
        (x + 1.5) * display_image.width / original_width
    )
    mark_y = int(
        (y + 1.5) * display_image.height / original_height
    )

    draw = ImageDraw.Draw(display_image)

    draw.rectangle(
        (
            mark_x - 7,
            mark_y - 7,
            mark_x + 7,
            mark_y + 7
        ),
        outline="red",
        width=2
    )

    marked_photo = ImageTk.PhotoImage(display_image)

    original_label.config(image=marked_photo)
    original_label.image = marked_photo

    # ==========================================
    # Display the 4x4 Matrix in a popup window
    # ==========================================

    patch_window = tk.Toplevel(root)
    patch_window.title("4x4 Grayscale Pixel Matrix")
    patch_window.geometry("440x440")
    patch_window.configure(bg="#F3F6FA")

    tk.Label(
        patch_window,
        text="4x4 Grayscale Pixel Patch",
        font=("Arial", 15, "bold"),
        bg="#F3F6FA"
    ).pack(pady=(18, 10))

    tk.Label(
        patch_window,
        text=f"Original Image: {original_width} x {original_height}",
        font=("Arial", 11),
        bg="#F3F6FA"
    ).pack(pady=5)

    tk.Label(
        patch_window,
        text=f"Top-left Coordinate: (x={x}, y={y})",
        font=("Arial", 11, "bold"),
        bg="#F3F6FA"
    ).pack(pady=5)

    matrix_frame = tk.Frame(
        patch_window,
        bg="#F3F6FA"
    )
    matrix_frame.pack(pady=15)

    # Show all 16 grayscale values
    for row in range(4):
        for col in range(4):

            pixel_value = int(patch[row, col])

            tk.Label(
                matrix_frame,
                text=str(pixel_value),
                font=("Consolas", 12, "bold"),
                width=5,
                height=2,
                bg="#E2E8F0",
                relief="solid",
                borderwidth=1
            ).grid(
                row=row,
                column=col,
                padx=3,
                pady=3
            )

    # Prepare text for the report
    matrix_text = "\n".join(
        " ".join(f"{int(value):3d}" for value in row)
        for row in patch
    )

    copy_text = (
        f"Original Image: {original_width} x {original_height}\n"
        f"Starting Coordinate: x={x}, y={y}\n"
        f"4x4 Grayscale Pixel Matrix:\n"
        f"{matrix_text}"
    )

    def copy_matrix():
        root.clipboard_clear()
        root.clipboard_append(copy_text)
        root.update()

        messagebox.showinfo(
            "Copied",
            "Matrix and coordinates copied successfully!"
        )

    ctk.CTkButton(
        patch_window,
        text="Copy Matrix + Coordinates",
        width=230,
        height=38,
        command=copy_matrix
    ).pack(pady=10)

    tk.Label(
        patch_window,
        text="Use these values for Section 3.1 manual convolution.",
        font=("Arial", 9),
        bg="#F3F6FA",
        fg="#475569"
    ).pack(pady=5)


# ------------------------------------------
# Shared Upload Image Components
# ------------------------------------------

# Upload Controls Frame
upload_frame = tk.Frame(root)
upload_frame.pack(pady=10)

# Function to select an image
def upload_image():

    global original_image

    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png"),
            ("All Files", "*.*")
        ]
    )

    if file_path:
        print("Selected Image:", file_path)

        # Open and validate the selected image
        try:
            with Image.open(file_path) as uploaded_image:
                new_image = ImageOps.exif_transpose(uploaded_image)
                new_image.load()

        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Invalid Image",
                "Unable to open the selected file.\n"
                "Please upload a valid JPG or PNG image."
            )
            print("Image Upload Error:", error)
            return

        # Store the image only after successful validation
        original_image = new_image

        print("Image Size:", original_image.size)

        # Clear previous FFT data when uploading a new image
        frequency_cache.clear()

        # Create a smaller copy for GUI display
        display_image = original_image.copy()
        display_image.thumbnail((350, 400))

        # Convert image to Tkinter format
        photo = ImageTk.PhotoImage(display_image)

        # Display image in Task 1
        original_label.config(image=photo, text="")
        original_label.image = photo
        reset_patch_selection()
        
        # Clear previous processing results
        gaussian_label.config(image="")
        gaussian_label.image = None

        unsharp_label.config(image="")
        unsharp_label.image = None

        # Remove old processed images
        globals().pop("gaussian_image", None)
        globals().pop("unsharp_image", None)


        # Clear previous Task 2 magnifier image data
        globals().pop("task2_spectrum_image", None)
        globals().pop("task2_lowpass_image", None)
        globals().pop("task2_highpass_image", None)

        # Display the same image in Task 2
        update_task2_original() 
        
        # Clear previous Task 2 processing results
        for result_label in (
            task2_spectrum_label,
            task2_lowpass_label,
            task2_highpass_label
        ):
            result_label.config(image="")
            result_label.image = None   

            
        # Display the same image in Task 3
        update_task3_original()

        # Clear previous Task 3 he result
        task3_he_label.config(image="", text="")
        task3_he_label.image = None

        # Remove old he processed image
        globals().pop("he_image", None)

        # Automatically apply Task 1 enhancement
        apply_gaussian()
        apply_unsharp()

        # Automatically apply Task 2 frequency enhancement
        apply_frequency_filters()

# Create Rounded Upload Image Button
upload_button = ctk.CTkButton(
    upload_frame,
    text="Upload Image",
    font=("Arial", 13, "bold"),
    width=160,
    height=40,
    corner_radius=30,
    fg_color="#2563EB",
    hover_color="#1D4ED8",
    command=upload_image
)
upload_button.pack(side=tk.LEFT, padx=(0, 10))

# Save Image Button
save_image_button = ctk.CTkButton(
    upload_frame,
    text="Save Image",
    font=("Arial", 12, "bold"),
    width=160,
    height=40,
    corner_radius=30,
    fg_color="#475569",
    hover_color="#334155",
    state="disabled"
)

save_image_button.pack(side=tk.LEFT, padx=10)



# ==========================================
# TASK 1 - SPATIAL ENHANCEMENT
# ==========================================


# ------------------------------------------
# TASK 1 Processing Function
# ------------------------------------------

# Gaussian Smoothing
def apply_gaussian():

    global gaussian_image

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        print("Please upload an image first.")
        return

    # Get Gaussian parameters from GUI
    ksize = int(kernel_size.get())
    sigma = float(sigma_value.get())

    print("Gaussian Kernel Size:", ksize)
    print("Gaussian Sigma:", sigma)


    # Convert Pillow image to NumPy array
    img_array = np.array(original_image.convert("RGB"))

    # Apply Gaussian Smoothing
    gaussian_result = cv2.GaussianBlur(
        img_array,
        (ksize, ksize),
        sigmaX=sigma
    )

    print("Gaussian Smoothing completed!")

    # Convert Gaussian result to Pillow Image
    gaussian_image = Image.fromarray(gaussian_result)

    # Create a smaller copy for GUI display
    gaussian_display = gaussian_image.copy()
    gaussian_display.thumbnail((350, 400))

    # Convert to Tkinter image
    gaussian_photo = ImageTk.PhotoImage(gaussian_display)

    # Display Gaussian result
    gaussian_label.config(image=gaussian_photo)
    gaussian_label.image = gaussian_photo

# Unsharp Masking
def apply_unsharp():
    global unsharp_image

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        print("Please upload an image first.")
        return

    # Get Sharpening Amount from GUI
    amount = float(sharpen_amount.get())

    print("Sharpening Amount:", amount)

    # Convert original image to NumPy array
    img_array = np.array(original_image.convert("RGB"))

    # Create a blurred image
    blurred_image = cv2.GaussianBlur(img_array, (5, 5), 1.0)

    # Apply Unsharp Masking
    unsharp_result = cv2.addWeighted(
        img_array, 1 + amount,
        blurred_image, -amount,
        0
    )

    print("Unsharp Masking completed!")

    # Convert Unsharp result to Pillow Image
    unsharp_image = Image.fromarray(unsharp_result)

    # Create a smaller copy for GUI display
    unsharp_display = unsharp_image.copy()
    unsharp_display.thumbnail((350, 400))

    # Convert to Tkinter image
    unsharp_photo = ImageTk.PhotoImage(unsharp_display)

    # Display Unsharp result
    unsharp_label.config(image=unsharp_photo)
    unsharp_label.image = unsharp_photo


# Function to save processed image
def save_processed_image(image, filename):

    if image is None:
        messagebox.showwarning(
            "No Image",
            "Please process the image first."
        )
        return

    save_path = filedialog.asksaveasfilename(
        defaultextension=".png",
        initialfile=filename,
        filetypes=[("PNG Image", "*.png")]
    )

    if save_path:
        try:
            image.save(save_path)
            messagebox.showinfo(
                "Success",
                "Processed image saved successfully!"
            )
        except Exception as error:
            messagebox.showerror(
                "Save Error",
                str(error)
            )


# Function to show Save Image options
def show_save_options():

    current_tab = notebook.index(notebook.select())

    # Task 1 - Spatial Enhancement
    if current_tab == 0:

        save_menu = tk.Menu(root, tearoff=0)

        save_menu.add_command(
            label="Gaussian Smoothing",
            command=lambda: save_processed_image(
                globals().get("gaussian_image"),
                "Gaussian_Result.png"
            )
        )

        save_menu.add_command(
            label="Unsharp Masking",
            command=lambda: save_processed_image(
                globals().get("unsharp_image"),
                "Unsharp_Result.png"
            )
        )

        try:
            save_menu.tk_popup(
                save_image_button.winfo_rootx(),
                save_image_button.winfo_rooty()
                + save_image_button.winfo_reqheight() - 95
            )
        finally:
            save_menu.grab_release()



    # Task 2 - Frequency Enhancement
    elif current_tab == 1:

        save_menu = tk.Menu(root, tearoff=0)

        save_menu.add_command(
            label="Magnitude Spectrum",
            command=lambda: save_processed_image(
                globals().get("task2_spectrum_image"),
                "Spectrum_Result.png"
            )
        )

        save_menu.add_command(
            label="Gaussian Low-Pass",
            command=lambda: save_processed_image(
                globals().get("task2_lowpass_image"),
                "LowPass_Result.png"
            )
        )

        save_menu.add_command(
            label="Gaussian High-Pass",
            command=lambda: save_processed_image(
                globals().get("task2_highpass_image"),
                "HighPass_Result.png"
            )
        )

        try:
            save_menu.update_idletasks()

            save_menu.tk_popup(
                save_image_button.winfo_rootx(),
                save_image_button.winfo_rooty()
                + save_image_button.winfo_reqheight() - 115
            )
        finally:
            save_menu.grab_release()


    # Task 3 - Colour Processing
    elif current_tab == 2:

        save_processed_image(
            globals().get("he_image"),
            "HE_Result.png"
        )


# Enable Save Image Button
save_image_button.configure(
    command=show_save_options,
    state="normal"
)


# ------------------------------------------
# Task 1 Main Layout
# ------------------------------------------

# Task 1 - Image Results Frame
task1_results_frame = tk.Frame(
    task1_tab,
    bg="#F3F6FA"
)
task1_results_frame.pack(pady=20)


# ------------------------------------------
# Task 1 Image Display Areas
# ------------------------------------------

# Original Image 
original_frame = tk.Frame(task1_results_frame, bg="#F3F6FA")
original_frame.pack(side=tk.LEFT, padx=10, anchor="n")

# Original Image Title
tk.Label(
    original_frame,
    text="Original Image",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

# Original Image Display
original_label = tk.Label(original_frame, bg="#F3F6FA")
original_label.pack()


# Select 4x4 Pixel Patch Button
patch_select_button = ctk.CTkButton(
    original_frame,
    text="Select 4x4 Patch",
    font=("Arial", 11, "bold"),
    width=180,
    height=35,
    corner_radius=20,
    fg_color="#0F766E",
    hover_color="#115E59",
    command=begin_patch_selection
)
patch_select_button.pack(pady=(10, 5))

# 4x4 Patch Selection Status
patch_status_label = tk.Label(
    original_frame,
    text="Select 4x4 original pixels for manual calculation.",
    font=("Arial", 9),
    bg="#F3F6FA",
    fg="#475569",
    wraplength=300
)
patch_status_label.pack(pady=3)


# Gaussian Smoothing
gaussian_frame = tk.Frame(task1_results_frame, bg="#F3F6FA")
gaussian_frame.pack(side=tk.LEFT, padx=10, anchor="n")

# Gaussian Smoothing Title
tk.Label(
    gaussian_frame,
    text="Gaussian Smoothing",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

# Gaussian Result Image Display
gaussian_label = tk.Label(gaussian_frame, bg="#F3F6FA")
gaussian_label.pack()


# Unsharp Masking 
unsharp_frame = tk.Frame(task1_results_frame, bg="#F3F6FA")
unsharp_frame.pack(side=tk.LEFT, padx=10, anchor="n")

# Unsharp Masking Title
tk.Label(
    unsharp_frame,
    text="Unsharp Masking",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

# Unsharp Masking Image Display
unsharp_label = tk.Label(unsharp_frame, bg="#F3F6FA")
unsharp_label.pack()


# ------------------------------------------
# Task 1 Magnifier Mouse Bindings
# ------------------------------------------

# Original Image
original_label.bind("<ButtonPress-1>", handle_original_image_click)
original_label.bind("<B1-Motion>", move_magnifier)
original_label.bind("<ButtonRelease-1>", stop_magnifier)

# Gaussian Smoothing
gaussian_label.bind("<ButtonPress-1>", start_magnifier)
gaussian_label.bind("<B1-Motion>", move_magnifier)
gaussian_label.bind("<ButtonRelease-1>", stop_magnifier)

# Unsharp Masking
unsharp_label.bind("<ButtonPress-1>", start_magnifier)
unsharp_label.bind("<B1-Motion>", move_magnifier)
unsharp_label.bind("<ButtonRelease-1>", stop_magnifier)


# ------------------------------------------
# Task 1 Processing Controls
# ------------------------------------------

# Gaussian Smoothing Controls 
gaussian_controls_frame = tk.Frame(
    task1_tab,
    bg="#F3F6FA"
)
gaussian_controls_frame.pack(pady=20)
# Kernel Size Label
tk.Label(
    gaussian_controls_frame,
    text="Gaussian Kernel Size:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


# Kernel Size Slider
kernel_size = tk.IntVar(value=3)

# Function to update Gaussian result when slider moves
def update_kernel_size(value):
    ksize = int(round(value))
    kernel_size.set(ksize)

    # Update displayed kernel size
    kernel_value_label.configure(text=f"{ksize} x {ksize}")

    # Real-time image processing
    if "original_image" in globals():
        apply_gaussian()


# Create Kernel Size Slider
kernel_slider = ctk.CTkSlider(
    gaussian_controls_frame,
    from_=3,
    to=15,
    number_of_steps=6,
    width=180,
    height=20,
    variable=kernel_size,
    command=update_kernel_size
)

kernel_slider.pack(side=tk.LEFT, padx=5)

# Display current Kernel Size
kernel_value_label = tk.Label(
    gaussian_controls_frame,
    text="3 x 3",
    font=("Arial", 11, "bold"),
    bg="#F3F6FA"
)

kernel_value_label.pack(side=tk.LEFT, padx=5)


# Sigma Label
tk.Label(
    gaussian_controls_frame,
    text="Sigma (σ):",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


# Sigma Slider
sigma_value = tk.DoubleVar(value=1.0)

# Function to update Gaussian result when Sigma changes
def update_sigma(value):
    sigma = float(value)

    # Update displayed Sigma value
    sigma_value_label.configure(text=f"{sigma:.1f}")

    # Real-time image processing
    if "original_image" in globals():
        apply_gaussian()


# Create Sigma Slider
sigma_slider = ctk.CTkSlider(
    gaussian_controls_frame,
    from_=0.5,
    to=5.0,
    number_of_steps=45,
    width=180,
    height=20,
    variable=sigma_value,
    command=update_sigma
)

sigma_slider.pack(side=tk.LEFT, padx=5)

# Display current Sigma value
sigma_value_label = tk.Label(
    gaussian_controls_frame,
    text="1.0",
    font=("Arial", 11, "bold"),
    bg="#F3F6FA"
)

sigma_value_label.pack(side=tk.LEFT, padx=5)


# Unsharp Masking Controls
unsharp_controls_frame = tk.Frame(
    task1_tab,
    bg="#F3F6FA"
)
unsharp_controls_frame.pack(pady=15)

# Sharpening Amount Label
tk.Label(
    unsharp_controls_frame,
    text="Sharpening Amount:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


# Sharpening Amount Slider
sharpen_amount = tk.DoubleVar(value=1.0)

# Function to update Unsharp result when slider moves
def update_sharpen_amount(value):
    amount = float(value)

    # Update displayed Sharpening Amount
    sharpen_value_label.configure(text=f"{amount:.1f}")

    # Real-time image processing
    if "original_image" in globals():
        apply_unsharp()


# Create Sharpening Amount Slider
sharpen_slider = ctk.CTkSlider(
    unsharp_controls_frame,
    from_=0.1,
    to=3.0,
    number_of_steps=29,
    width=180,
    height=20,
    variable=sharpen_amount,
    command=update_sharpen_amount
)

sharpen_slider.pack(side=tk.LEFT, padx=5)

# Display current Sharpening Amount
sharpen_value_label = tk.Label(
    unsharp_controls_frame,
    text="1.0",
    font=("Arial", 11, "bold"),
    bg="#F3F6FA"
)

sharpen_value_label.pack(side=tk.LEFT, padx=5)


# ==========================================
# TASK 2 - FREQUENCY ENHANCEMENT
# ==========================================


# ------------------------------------------
# Task 2 Main Layout
# ------------------------------------------

# Result Frame
task2_results_frame = tk.Frame(
    task2_tab,
    bg="#F3F6FA"
)
task2_results_frame.pack(pady=20)

# Top Row
task2_top_row = tk.Frame(
    task2_results_frame,
    bg="#F3F6FA"
)
task2_top_row.pack(pady=10)

# Bottom Row
task2_bottom_row = tk.Frame(
    task2_results_frame,
    bg="#F3F6FA"
)
task2_bottom_row.pack(pady=10)


# ------------------------------------------
# Image Display Areas
# ------------------------------------------

# Original Image
task2_original_frame = tk.Frame(task2_top_row, bg="#F3F6FA")
task2_original_frame.pack(side=tk.LEFT, padx=10, anchor="n")

tk.Label(
    task2_original_frame,
    text="Original Image",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

task2_original_label = tk.Label(task2_original_frame,bg="#F3F6FA")
task2_original_label.pack()


# Magnitude Spectrum 
task2_spectrum_frame = tk.Frame(task2_top_row, bg="#F3F6FA")
task2_spectrum_frame.pack(side=tk.LEFT, padx=10, anchor="n")

tk.Label(
    task2_spectrum_frame,
    text="Magnitude Spectrum",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

task2_spectrum_label = tk.Label(task2_spectrum_frame, bg="#F3F6FA")
task2_spectrum_label.pack()

# Gaussian Low-Pass Filter
task2_lowpass_frame = tk.Frame(task2_top_row, bg="#F3F6FA")
task2_lowpass_frame.pack(side=tk.LEFT, padx=10, anchor="n")

tk.Label(
    task2_lowpass_frame,
    text="Gaussian Low-Pass Filter",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

task2_lowpass_label = tk.Label(task2_lowpass_frame, bg="#F3F6FA")
task2_lowpass_label.pack()


# Gaussian High-Pass Filter
task2_highpass_frame = tk.Frame(task2_top_row, bg="#F3F6FA")
task2_highpass_frame.pack(side=tk.LEFT, padx=10, anchor="n")

tk.Label(
    task2_highpass_frame,
    text="Gaussian High-Pass Filter",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

task2_highpass_label = tk.Label(task2_highpass_frame, bg="#F3F6FA")
task2_highpass_label.pack()


# ------------------------------------------
# Task 2 Magnifier Mouse Bindings
# ------------------------------------------

# Original Image
task2_original_label.bind("<ButtonPress-1>", start_task2_magnifier)
task2_original_label.bind("<B1-Motion>", move_task2_magnifier)
task2_original_label.bind("<ButtonRelease-1>", stop_task2_magnifier)

# Magnitude Spectrum
task2_spectrum_label.bind("<ButtonPress-1>", start_task2_magnifier)
task2_spectrum_label.bind("<B1-Motion>", move_task2_magnifier)
task2_spectrum_label.bind("<ButtonRelease-1>", stop_task2_magnifier)

# Gaussian Low-Pass
task2_lowpass_label.bind("<ButtonPress-1>", start_task2_magnifier)
task2_lowpass_label.bind("<B1-Motion>", move_task2_magnifier)
task2_lowpass_label.bind("<ButtonRelease-1>", stop_task2_magnifier)

# Gaussian High-Pass
task2_highpass_label.bind("<ButtonPress-1>", start_task2_magnifier)
task2_highpass_label.bind("<B1-Motion>", move_task2_magnifier)
task2_highpass_label.bind("<ButtonRelease-1>", stop_task2_magnifier)


# ------------------------------------------
# Task 2 Frequency Filter Controls
# ------------------------------------------

# Controls Frame
task2_controls_frame = tk.Frame(
    task2_tab,
    bg="#F3F6FA"
)
task2_controls_frame.pack(pady=10)

# Cutoff Frequency Label
tk.Label(
    task2_controls_frame,
    text="Gaussian Low-Pass D0:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


# Cutoff Frequency Slider
cutoff_value = tk.IntVar(value=50)

# Independent cutoff frequency for Gaussian High-Pass
highpass_cutoff_value = tk.IntVar(value=50)

# Store the scheduled slider update
cutoff_update_job = None

# Update frequency filtering when slider moves
def update_cutoff(value):
    global cutoff_update_job

    cutoff = int(round(value))

    # Update displayed cutoff value immediately
    cutoff_value_label.configure(text=str(cutoff))
    cutoff_entry_var.set(str(cutoff))

    # Cancel the previous scheduled processing
    if cutoff_update_job is not None:
        root.after_cancel(cutoff_update_job)
        cutoff_update_job = None

    # Schedule frequency processing after slider movement pauses
    if "original_image" in globals():
        cutoff_update_job = root.after(
            120,
            process_cutoff_update
        )


# Process the latest cutoff value
def process_cutoff_update():
    global cutoff_update_job

    cutoff_update_job = None
    apply_frequency_filters("lowpass")


# Create Cutoff Frequency Slider
cutoff_slider = ctk.CTkSlider(
    task2_controls_frame,
    from_=5,
    to=150,
    number_of_steps=145,
    width=250,
    height=20,
    variable=cutoff_value,
    command=update_cutoff
)

cutoff_slider.pack(side=tk.LEFT, padx=5)

# Display current Low-Pass D0 value
cutoff_value_label = tk.Label(
    task2_controls_frame,
    text="50",
    font=("Arial", 11, "bold"),
    bg="#F3F6FA"
)

cutoff_value_label.pack(side=tk.LEFT, padx=5)

# ------------------------------------------
# Task 2 Gaussian Low-Pass D0 Input and Quick Selection
# ------------------------------------------


# Input value for cutoff frequency
cutoff_entry_var = tk.StringVar(value="50")


# Set D0 from input box or quick selection
def set_cutoff_value(value):

    # Update Slider and its variable
    cutoff_value.set(value)
    cutoff_slider.set(value)

    # Run the existing slider update function
    update_cutoff(value)


# Apply manually entered D0
def apply_cutoff_input(event=None):

    try:
        value = int(cutoff_entry_var.get().strip())

        # Keep D0 within the Slider range
        if not 5 <= value <= 150:
            raise ValueError

    except ValueError:
        messagebox.showwarning(
            "Invalid D0",
            "Please enter a whole number between 5 and 150."
        )

        # Restore the previous valid value
        cutoff_entry_var.set(str(cutoff_value.get()))
        return

    set_cutoff_value(value)


# Create a row below the D0 Slider
task2_quick_frame = tk.Frame(
    task2_tab,
    bg="#F3F6FA"
)
task2_quick_frame.pack(pady=(0, 10))


# Input label
tk.Label(
    task2_quick_frame,
    text="Enter D0:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


# D0 Input Box
cutoff_entry = ctk.CTkEntry(
    task2_quick_frame,
    textvariable=cutoff_entry_var,
    width=85,
    height=32,
    font=("Arial", 12),
    justify="center"
)
cutoff_entry.pack(side=tk.LEFT, padx=5)

# Press Enter to apply the value
cutoff_entry.bind("<Return>", apply_cutoff_input)


# Apply Button
cutoff_apply_button = ctk.CTkButton(
    task2_quick_frame,
    text="Apply",
    width=70,
    height=32,
    corner_radius=20,
    fg_color="#0D9488",
    command=apply_cutoff_input
)
cutoff_apply_button.pack(side=tk.LEFT, padx=5)


# Quick Selection Buttons: 50, 100, 150
for value in (50, 100, 150):

    quick_button = ctk.CTkButton(
        task2_quick_frame,
        text=str(value),
        width=65,
        height=32,
        corner_radius=20,
        fg_color="#475569",
        hover_color="#334155",
        command=lambda v=value: set_cutoff_value(v)
    )

    quick_button.pack(side=tk.LEFT, padx=5)




# ------------------------------------------
# Gaussian High-Pass D0 Controls
# ------------------------------------------

highpass_update_job = None
highpass_entry_var = tk.StringVar(value="50")


# Update High-Pass D0 when Slider moves
def update_highpass_cutoff(value):
    global highpass_update_job

    highpass_d0 = int(round(value))

    # Update displayed values
    highpass_value_label.configure(text=str(highpass_d0))
    highpass_entry_var.set(str(highpass_d0))

    # Cancel previously scheduled processing
    if highpass_update_job is not None:
        root.after_cancel(highpass_update_job)
        highpass_update_job = None

    # Schedule processing after movement pauses
    if "original_image" in globals():
        highpass_update_job = root.after(
            120,
            process_highpass_update
        )


def process_highpass_update():
    global highpass_update_job

    highpass_update_job = None
    apply_frequency_filters("highpass")


# High-Pass Slider Row
highpass_controls_frame = tk.Frame(
    task2_tab,
    bg="#F3F6FA"
)
highpass_controls_frame.pack(pady=(10, 5))


tk.Label(
    highpass_controls_frame,
    text="Gaussian High-Pass D0:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


highpass_slider = ctk.CTkSlider(
    highpass_controls_frame,
    from_=5,
    to=150,
    number_of_steps=145,
    width=250,
    height=20,
    variable=highpass_cutoff_value,
    command=update_highpass_cutoff
)
highpass_slider.pack(side=tk.LEFT, padx=5)


highpass_value_label = tk.Label(
    highpass_controls_frame,
    text="50",
    font=("Arial", 11, "bold"),
    bg="#F3F6FA"
)
highpass_value_label.pack(side=tk.LEFT, padx=5)


# Set High-Pass D0 from Input or Quick Buttons
def set_highpass_cutoff_value(value):

    highpass_cutoff_value.set(value)
    highpass_slider.set(value)
    update_highpass_cutoff(value)


# Apply manually entered High-Pass D0
def apply_highpass_input(event=None):

    try:
        value = int(highpass_entry_var.get().strip())

        if not 5 <= value <= 150:
            raise ValueError

    except ValueError:
        messagebox.showwarning(
            "Invalid High-Pass D0",
            "Please enter a whole number between 5 and 150."
        )

        highpass_entry_var.set(
            str(highpass_cutoff_value.get())
        )
        return

    set_highpass_cutoff_value(value)


# High-Pass Input and Quick Selection Row
highpass_quick_frame = tk.Frame(
    task2_tab,
    bg="#F3F6FA"
)
highpass_quick_frame.pack(pady=(0, 10))


tk.Label(
    highpass_quick_frame,
    text="Enter High-Pass D0:",
    font=("Arial", 11),
    bg="#F3F6FA"
).pack(side=tk.LEFT, padx=5)


highpass_entry = ctk.CTkEntry(
    highpass_quick_frame,
    textvariable=highpass_entry_var,
    width=85,
    height=32,
    font=("Arial", 12),
    justify="center"
)
highpass_entry.pack(side=tk.LEFT, padx=5)

highpass_entry.bind("<Return>", apply_highpass_input)


highpass_apply_button = ctk.CTkButton(
    highpass_quick_frame,
    text="Apply",
    width=70,
    height=32,
    corner_radius=20,
    fg_color="#0D9488",
    command=apply_highpass_input
)
highpass_apply_button.pack(side=tk.LEFT, padx=5)


# High-Pass Quick Selection Buttons
for value in (50, 100, 150):

    highpass_quick_button = ctk.CTkButton(
        highpass_quick_frame,
        text=str(value),
        width=65,
        height=32,
        corner_radius=20,
        fg_color="#475569",
        hover_color="#334155",
        command=lambda v=value: set_highpass_cutoff_value(v)
    )

    highpass_quick_button.pack(side=tk.LEFT, padx=5)


# ------------------------------------------
# Task 2 Functions
# ------------------------------------------

# Store FFT data for the uploaded image
frequency_cache = {}

# Display uploaded image in Task 2
def update_task2_original():
    if "original_image" not in globals():
        return

    task2_display = original_image.copy()
    task2_display.thumbnail((260, 360))

    task2_photo = ImageTk.PhotoImage(task2_display)

    task2_original_label.config(image=task2_photo)
    task2_original_label.image = task2_photo


# Frequency Domain Image Processing
def apply_frequency_filters(mode="both"):

    global task2_spectrum_image
    global task2_lowpass_image
    global task2_highpass_image

    if "original_image" not in globals():
        print("Please upload an image first.")
        return

    # Calculate FFT only once for each uploaded image
    if not frequency_cache:

        grayscale_image = original_image.convert("L")
        grayscale_array = np.array(grayscale_image)

        fft_result = np.fft.fft2(grayscale_array)
        fft_shifted = np.fft.fftshift(fft_result)

        # Magnitude Spectrum
        magnitude_spectrum = np.log1p(np.abs(fft_shifted))

        spectrum_normalized = cv2.normalize(
            magnitude_spectrum,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        spectrum_image = Image.fromarray(
            spectrum_normalized.astype(np.uint8)
        )

        # Frequency Distance Matrix
        rows, cols = grayscale_array.shape

        center_row = rows // 2
        center_col = cols // 2

        u, v = np.ogrid[:rows, :cols]

        distance_squared = (
            (u - center_row) ** 2
            + (v - center_col) ** 2
        )

        frequency_cache["fft_shifted"] = fft_shifted
        frequency_cache["distance_squared"] = distance_squared
        frequency_cache["spectrum_image"] = spectrum_image

        print("FFT calculated and cached!")

    fft_shifted = frequency_cache["fft_shifted"]
    distance_squared = frequency_cache["distance_squared"]

    # ------------------------------------------
    # Display Magnitude Spectrum on Image Upload
    # ------------------------------------------

    if mode == "both":

        task2_spectrum_image = frequency_cache["spectrum_image"]

        spectrum_display = task2_spectrum_image.copy()
        spectrum_display.thumbnail((260, 360))

        spectrum_photo = ImageTk.PhotoImage(spectrum_display)

        task2_spectrum_label.config(image=spectrum_photo)
        task2_spectrum_label.image = spectrum_photo

    # ------------------------------------------
    # Gaussian Low-Pass Filtering
    # ------------------------------------------

    if mode in ("both", "lowpass"):

        lowpass_d0 = int(cutoff_value.get())

        gaussian_lowpass_mask = np.exp(
            -distance_squared / (2 * lowpass_d0 ** 2)
        )

        lowpass_filtered_fft = (
            fft_shifted * gaussian_lowpass_mask
        )

        lowpass_spatial = np.fft.ifft2(
            np.fft.ifftshift(lowpass_filtered_fft)
        )

        lowpass_real = np.real(lowpass_spatial)

        lowpass_uint8 = np.clip(
            lowpass_real, 0, 255
        ).astype(np.uint8)

        task2_lowpass_image = Image.fromarray(lowpass_uint8)

        lowpass_display = task2_lowpass_image.copy()
        lowpass_display.thumbnail((260, 360))

        lowpass_photo = ImageTk.PhotoImage(lowpass_display)

        task2_lowpass_label.config(image=lowpass_photo)
        task2_lowpass_label.image = lowpass_photo

        print("Low-Pass D0:", lowpass_d0)
        print("Low-Pass filtering updated!")

    # ------------------------------------------
    # Gaussian High-Pass Filtering
    # ------------------------------------------

    if mode in ("both", "highpass"):

        highpass_d0 = int(highpass_cutoff_value.get())

        gaussian_highpass_mask = 1 - np.exp(
            -distance_squared / (2 * highpass_d0 ** 2)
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

        task2_highpass_image = Image.fromarray(
            highpass_normalized.astype(np.uint8)
        )

        highpass_display = task2_highpass_image.copy()
        highpass_display.thumbnail((260, 360))

        highpass_photo = ImageTk.PhotoImage(highpass_display)

        task2_highpass_label.config(image=highpass_photo)
        task2_highpass_label.image = highpass_photo

        print("High-Pass D0:", highpass_d0)
        print("High-Pass filtering updated!")


# ==========================================
# TASK 3 - COLOUR PROCESSING
# ==========================================

# ------------------------------------------
# Task 3 Main Layout
# ------------------------------------------

# Image Results Frame

task3_results_frame = tk.Frame(
    task3_tab,
    bg="#F3F6FA"
)
task3_results_frame.pack(pady=20)


# ------------------------------------------
# Task 3 Image Display Areas
# ------------------------------------------

# Original RGB Image
task3_original_frame = tk.Frame(task3_results_frame, bg="#F3F6FA")
task3_original_frame.pack(side=tk.LEFT, padx=10, anchor="n")

# Original RGB Image Title
tk.Label(
    task3_original_frame,
    text="Original RGB Image",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)

# Original RGB Image Display
task3_original_label = tk.Label(task3_original_frame, bg="#F3F6FA")
task3_original_label.pack()


# he Enhanced Image
task3_he_frame = tk.Frame(task3_results_frame, bg="#F3F6FA")
task3_he_frame.pack(side=tk.LEFT, padx=10, anchor="n")

# he Enhanced Image Title
tk.Label(
    task3_he_frame,
    text="HSV Histogram Equalization",
    font=("Arial", 12, "bold"),
    bg="#F3F6FA"
).pack(pady=5)


# he Enhanced Image Display
task3_he_label = tk.Label(
    task3_he_frame,
    bg="#F3F6FA"
)
task3_he_label.pack()



# ------------------------------------------
# Task 3 Magnifier Mouse Bindings
# ------------------------------------------

# Original RGB Image
task3_original_label.bind("<ButtonPress-1>", start_task3_magnifier)
task3_original_label.bind("<B1-Motion>", move_task3_magnifier)
task3_original_label.bind("<ButtonRelease-1>", stop_task3_magnifier)

# he Enhanced Image
task3_he_label.bind("<ButtonPress-1>", start_task3_magnifier)
task3_he_label.bind("<B1-Motion>", move_task3_magnifier)
task3_he_label.bind("<ButtonRelease-1>", stop_task3_magnifier)


# ------------------------------------------
# Task 3 Processing Controls
# ------------------------------------------

# he Controls Frame
task3_controls_frame = tk.Frame(
    task3_tab,
    bg="#F3F6FA"
)
task3_controls_frame.pack(pady=20)


# ------------------------------------------
# Task 3 Processing Functions
# ------------------------------------------

# Display uploaded image in Task 3
def update_task3_original():
    if "original_image" not in globals():
        return

    # Create a smaller copy for GUI display
    task3_display = original_image.convert("RGB")
    task3_display.thumbnail((450, 450))

    # Convert to Tkinter image
    task3_photo = ImageTk.PhotoImage(task3_display)

    # Display original image in Task 3
    task3_original_label.config(image=task3_photo, text="")
    task3_original_label.image = task3_photo



# Apply HSV-Based Histogram Equalization
def apply_he():

    global he_image

    # Check whether an image has been uploaded
    if "original_image" not in globals():
        print("Please upload an image first.")
        return

    # Convert Pillow image to RGB NumPy array
    img_array = np.array(original_image.convert("RGB"))

    # Convert RGB to HSV Colour Space
    hsv_image = cv2.cvtColor(
        img_array,
        cv2.COLOR_RGB2HSV
    )

    print("RGB to HSV Conversion completed!")

    # Extract HSV Channels
    h_channel, s_channel, v_channel = cv2.split(hsv_image)

    print("HSV Channels extracted!")

    # Apply Histogram Equalization to V Channel
    enhanced_v_channel = cv2.equalizeHist(v_channel)

    print("Histogram Equalization applied to V Channel!")

    # Merge HSV Channels
    enhanced_hsv_image = cv2.merge(
        (h_channel, s_channel, enhanced_v_channel)
    )

    print("Enhanced HSV Channels merged!")

    # Convert Enhanced HSV Back to RGB
    enhanced_rgb_image = cv2.cvtColor(
        enhanced_hsv_image,
        cv2.COLOR_HSV2RGB
    )

    print("HSV to RGB Conversion completed!")

    # Convert Enhanced RGB Array to Pillow Image
    he_image = Image.fromarray(enhanced_rgb_image)

    # Create a smaller copy for GUI display
    he_display = he_image.copy()
    he_display.thumbnail((450, 450))

    # Convert to Tkinter image
    he_photo = ImageTk.PhotoImage(he_display)

    # Display Histogram Equalization Result
    task3_he_label.config(image=he_photo, text="")
    task3_he_label.image = he_photo

    print("Histogram Equalization Result displayed!")


# ------------------------------------------
# Task 3 Apply Button
# ------------------------------------------


# Apply Histogram Equalization Button
apply_he_button = ctk.CTkButton(
    task3_controls_frame,
    text="Apply Histogram Equalization",
    font=("Arial", 12, "bold"),
    width=240,
    height=38,
    corner_radius=30,
    fg_color="#0D9488",
    hover_color="#0F766E",
    command=apply_he
)

apply_he_button.pack(side=tk.LEFT, padx=15)


# Start the GUI application
root.mainloop()
