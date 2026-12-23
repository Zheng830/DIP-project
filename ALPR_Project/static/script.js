// ==========================================
// PAGE NAVIGATION
// ==========================================

const navItems = document.querySelectorAll(".nav-item");
const pages = document.querySelectorAll(".page");
const pageTitle = document.getElementById("page-title");

function showPage(pageId) {

    const targetPage = document.getElementById(pageId);

    if (!targetPage || !targetPage.classList.contains("page")) {
        return;
    }

    pages.forEach(page => {
        page.hidden = page.id !== pageId;
    });

    if (pageId === "scanner" && phoneLayout.matches && scanToggle) {
        startScanner();
    } else if (cameraSession || (scanResult && !scanResult.hidden)) {
        stopScanner("");
    }

    navItems.forEach(item => {

        const isActive = item.dataset.page === pageId;

        item.classList.toggle("active", isActive);

        if (isActive) {
            pageTitle.textContent = item.textContent.trim();
            item.setAttribute("aria-current", "page");
        } else {
            item.removeAttribute("aria-current");
        }

    });

}


// SIDEBAR BUTTONS

navItems.forEach(item => {

    item.addEventListener("click", () => {

        showPage(item.dataset.page);

    });

});


// DASHBOARD BUTTONS

document.querySelectorAll("[data-target]").forEach(button => {

    button.addEventListener("click", () => {

        showPage(button.dataset.target);

    });

});


// ==========================================
// IMAGE UPLOAD AND PREVIEW
// ==========================================

const imageInput = document.getElementById("image-input");
const browseButton = document.getElementById("browse-button");
const uploadZone = document.getElementById("upload-zone");
const previewContainer = document.getElementById("preview-container");
const uploadedImage = document.getElementById("uploaded-image");
const uploadError = document.getElementById("upload-error");

let selectedImageFile = null;
let imageObjectURL = null;

const allowedExtensions = ["jpg", "jpeg", "png", "bmp"];


// DISPLAY ERROR

function showUploadError(message) {

    uploadError.textContent = message;
    uploadError.hidden = false;

}


// FORMAT FILE SIZE

function formatFileSize(bytes) {

    if (bytes < 1024) {
        return bytes + " B";
    }

    if (bytes < 1024 * 1024) {
        return (bytes / 1024).toFixed(2) + " KB";
    }

    return (bytes / (1024 * 1024)).toFixed(2) + " MB";

}


// HANDLE SELECTED IMAGE

// Mobile photo pickers can return a MIME type without a matching suffix.
// Decode extra formats on the phone, before the existing OpenCV upload path.
const desktopAccept = imageInput.accept;
const standardPhotos = {
    "image/jpeg": "jpg", "image/png": "png", "image/bmp": "bmp"
};
let selectionVersion = 0;

function configurePicker() {
    imageInput.accept = phoneLayout.matches ? "image/*" : desktopAccept;
}

async function prepareMobilePhoto(file) {
    const type = file.type.toLowerCase();
    const suffix = file.name.split(".").pop().toLowerCase();
    const name = file.name.replace(/\.[^.]+$/, "") || "photo";
    if (standardPhotos[type]) {
        const ext = standardPhotos[type];
        if (suffix === ext || (ext === "jpg" && suffix === "jpeg")) return file;
        return new File([file], name + "." + ext, {type});
    }
    if ((!type || type === "application/octet-stream") && allowedExtensions.includes(suffix)) {
        return file;
    }
    if (!["heic", "heif", "webp", "avif"].includes(suffix) &&
        !["image/heic", "image/heif", "image/webp", "image/avif"].includes(type)) {
        throw new Error("Unsupported photo format");
    }

    const url = URL.createObjectURL(file);
    const photo = new Image();
    const canvas = document.createElement("canvas");
    try {
        photo.src = url;
        await photo.decode();
        // Bound canvas memory on phones. Existing JPEG/PNG/BMP files bypass this.
        const scale = Math.min(1, 4096 / Math.max(photo.naturalWidth, photo.naturalHeight),
            Math.sqrt(12000000 / (photo.naturalWidth * photo.naturalHeight)));
        canvas.width = Math.max(1, Math.floor(photo.naturalWidth * scale));
        canvas.height = Math.max(1, Math.floor(photo.naturalHeight * scale));
        canvas.getContext("2d").drawImage(photo, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.95));
        if (!blob) throw new Error("Could not convert photo");
        return new File([blob], name + ".jpg", {type: "image/jpeg"});
    } finally {
        URL.revokeObjectURL(url);
        canvas.width = canvas.height = 0;
    }
}

async function handleImage(file) {
    if (!file) return;

    const version = ++selectionVersion;
    uploadError.hidden = true;
    if (phoneLayout.matches && file.size <= 20 * 1024 * 1024) {
        try {
            file = await prepareMobilePhoto(file);
        } catch (error) {
            if (version === selectionVersion) {
                showUploadError("This browser cannot open that photo. Choose a JPG or PNG.");
            }
            return;
        }
        if (version !== selectionVersion) return;
    }

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedExtensions.includes(extension)) {

        showUploadError("Unsupported image format.");
        return;

    }

    if (file.size > 20 * 1024 * 1024) {

        showUploadError("Image size must not exceed 20 MB.");
        return;

    }

    // RELEASE PREVIOUS IMAGE

    if (imageObjectURL) {
        URL.revokeObjectURL(imageObjectURL);
    }

    selectedImageFile = null;
    previewContainer.hidden = true;

    resetPreprocessingResults();

    imageObjectURL = URL.createObjectURL(file);

    const currentURL = imageObjectURL;

    uploadedImage.onload = function () {

        if (currentURL !== imageObjectURL) {
            return;
        }

        selectedImageFile = file;

        resetPreprocessingResults();

        document.getElementById("image-name").textContent =
            file.name;

        document.getElementById("image-resolution").textContent =
            uploadedImage.naturalWidth + " × " +
            uploadedImage.naturalHeight + " pixels";

        document.getElementById("image-size").textContent =
            formatFileSize(file.size);

        document.getElementById("image-format").textContent =
            extension.toUpperCase();

        previewContainer.hidden = false;

    };

    uploadedImage.onerror = function () {

        if (currentURL !== imageObjectURL) {
            return;
        }

        removeSelectedImage();

        showUploadError("Unable to load the selected image.");

    };

    uploadedImage.src = imageObjectURL;

}


// BROWSE FILES

browseButton.addEventListener("click", () => {

    imageInput.click();

});

imageInput.addEventListener("change", () => {

    handleImage(imageInput.files[0]);

    imageInput.value = "";

});


// DRAG AND DROP

uploadZone.addEventListener("dragover", event => {

    event.preventDefault();

    uploadZone.classList.add("dragover");

});

uploadZone.addEventListener("dragleave", () => {

    uploadZone.classList.remove("dragover");

});

uploadZone.addEventListener("drop", event => {

    event.preventDefault();

    uploadZone.classList.remove("dragover");

    handleImage(event.dataTransfer.files[0]);

});


// REMOVE IMAGE

function removeSelectedImage() {

    selectionVersion++;
    selectedImageFile = null;

    resetPreprocessingResults();

    if (imageObjectURL) {

        URL.revokeObjectURL(imageObjectURL);

        imageObjectURL = null;

    }

    uploadedImage.removeAttribute("src");

    imageInput.value = "";

    previewContainer.hidden = true;

    uploadError.hidden = true;

}

document.getElementById("remove-image")
    .addEventListener("click", removeSelectedImage);

// ==========================================
// AUTOMATIC PROCESSING
// ==========================================

const runPreprocessingButton =
    document.getElementById("run-preprocessing");

const processingImageName =
    document.getElementById("processing-image-name");

const processingStatus =
    document.getElementById("processing-status");

const preprocessingResults =
    document.getElementById("preprocessing-results");

const characterGrid =
    document.getElementById("automatic-character-grid");

const parameterGrid =
    document.getElementById("automatic-parameters");

const automaticStages = [
    "original",
    "plate_localization",
    "plate_crop",
    "binary_plate"
];

let processingRequestId = 0;


// ==========================================
// RESET RESULTS
// ==========================================

function resetPreprocessingResults() {

    processingRequestId++;

    preprocessingResults.hidden = true;

    processingStatus.hidden = true;

    automaticStages.forEach(stage => {

        document.getElementById("result-" + stage)
            .removeAttribute("src");

    });

    characterGrid.replaceChildren();

    parameterGrid.replaceChildren();

    document.getElementById(
        "auto-detection-status"
    ).textContent = "—";

    document.getElementById(
        "auto-character-count"
    ).textContent = "—";

    document.getElementById(
        "auto-segmentation-score"
    ).textContent = "—";

    document.getElementById(
        "auto-processing-time"
    ).textContent = "—";

    processingImageName.textContent =
        selectedImageFile
            ? selectedImageFile.name
            : "No image selected";

    document.getElementById("manual-image-name").textContent =
        selectedImageFile
            ? selectedImageFile.name
            : "No image selected";

    resetManualResults();

    runPreprocessingButton.disabled =
        !selectedImageFile;

    runPreprocessingButton.textContent =
        "Run Automatic Processing";

}


// ==========================================
// PROCESSING STATUS
// ==========================================

function showProcessingStatus(message, type) {

    processingStatus.textContent = message;

    processingStatus.className =
        "processing-status " + type;

    processingStatus.hidden = false;

}


// ==========================================
// DISPLAY CHARACTERS
// ==========================================

function displayCharacters(characters) {

    characterGrid.replaceChildren();

    characters.forEach((imageData, index) => {

        const card = document.createElement("div");

        card.className = "character-card";

        const preview = document.createElement("div");

        preview.className = "character-preview";

        const image = document.createElement("img");

        image.src = imageData;

        image.alt = "Character " + (index + 1);

        const label = document.createElement("span");

        label.className = "character-label";

        label.textContent = "Character " + (index + 1);

        preview.appendChild(image);

        card.appendChild(preview);

        card.appendChild(label);

        characterGrid.appendChild(card);

    });

}


// ==========================================
// DISPLAY SELECTED PARAMETERS
// ==========================================

function displayParameters(parameters) {

    parameterGrid.replaceChildren();

    const parameterItems = [

        [
            "Enhancement Profile",
            parameters.enhancement_profile
        ],

        [
            "Gaussian Kernel",
            parameters.gaussian_kernel + " × " +
            parameters.gaussian_kernel
        ],

        [
            "Gaussian Sigma",
            parameters.gaussian_sigma
        ],

        [
            "Unsharp Amount",
            parameters.unsharp_amount
        ],

        [
            "HSV Equalization",
            parameters.hsv_equalization
                ? "Enabled"
                : "Disabled"
        ],

        [
            "Canny Thresholds",
            parameters.canny_parameters.join(", ")
        ],

        [
            "Closing Kernel",
            parameters.closing_kernel.join(" × ")
        ],

        [
            "Threshold Method",
            parameters.threshold_method
        ],

        [
            "Threshold Parameters",
            parameters.threshold_parameters
        ]

    ];

    parameterItems.forEach(([name, value]) => {

        const item = document.createElement("div");

        item.className = "parameter-item";

        const label = document.createElement("strong");

        label.textContent = name;

        const content = document.createElement("span");

        content.textContent =
            typeof value === "object"
                ? JSON.stringify(value)
                : String(value);

        item.appendChild(label);

        item.appendChild(content);

        parameterGrid.appendChild(item);

    });

}


// ==========================================
// RUN AUTOMATIC PROCESSING
// ==========================================

async function runAutomaticProcessing() {

    if (!selectedImageFile) {

        showProcessingStatus(
            "Please upload a vehicle image first.",
            "error"
        );

        return;

    }

    resetPreprocessingResults();

    const requestId = ++processingRequestId;

    const currentFile = selectedImageFile;

    runPreprocessingButton.disabled = true;

    runPreprocessingButton.textContent =
        "Processing...";

    showProcessingStatus(

        "Searching image enhancement, edge detection, " +
        "morphological and thresholding parameters. " +
        "Processing time depends on image complexity.",

        "loading"

    );

    const formData = new FormData();

    formData.append("image", currentFile);

    try {

        const response = await fetch("/api/automatic", {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (requestId !== processingRequestId) {
            return;
        }

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "Automatic processing failed."
            );

        }


        // NO VALID CANDIDATE

        if (!data.plate_found) {

            showProcessingStatus(

                "No valid plate candidate found. " +
                "Search time: " +
                Number(data.processing_time).toFixed(2) +
                " seconds.",

                "error"

            );

            return;

        }


        // DISPLAY SUMMARY

        document.getElementById(
            "auto-detection-status"
        ).textContent = "Candidate Found";

        document.getElementById(
            "auto-character-count"
        ).textContent = data.character_count;

        document.getElementById(
            "auto-segmentation-score"
        ).textContent =
            Number(data.segmentation_score).toFixed(2) +
            " / 100";

        document.getElementById(
            "auto-processing-time"
        ).textContent =
            Number(data.processing_time).toFixed(2) +
            " s";


        // DISPLAY PROCESSING IMAGES

        automaticStages.forEach(stage => {

            document.getElementById(
                "result-" + stage
            ).src = data.images[stage];

        });


        // DISPLAY CHARACTERS

        displayCharacters(data.characters);


        // DISPLAY SELECTED PARAMETERS

        displayParameters(data.parameters);


        // SHOW RESULTS

        preprocessingResults.hidden = false;

        showProcessingStatus(

            "Automatic segmentation completed. " +
            "Character recognition is pending integration.",

            "success"

        );

    } catch (error) {

        if (requestId === processingRequestId) {

            showProcessingStatus(
                error.message,
                "error"
            );

        }

    } finally {

        if (requestId === processingRequestId) {

            runPreprocessingButton.disabled =
                !selectedImageFile;

            runPreprocessingButton.textContent =
                "Run Automatic Processing";

        }

    }

}


// ==========================================
// PROCESS BUTTON EVENT
// ==========================================

runPreprocessingButton.addEventListener(
    "click",
    runAutomaticProcessing
);

// ==========================================
// MANUAL PROCESSING INTEGRATION
// ==========================================

const runManualButton =
    document.getElementById("run-manual-processing");

const manualStatus =
    document.getElementById("manual-status");

const manualResults =
    document.getElementById("manual-results");

const manualPlaceholder =
    document.getElementById("manual-results-placeholder");

let manualRequestId = 0;


// RESET MANUAL RESULTS

function resetManualResults() {

    manualRequestId++;

    manualResults.hidden = true;
    manualStatus.hidden = true;
    manualPlaceholder.hidden = false;

    document.getElementById("manual-image-name").textContent =
        selectedImageFile
            ? selectedImageFile.name
            : "No image selected";

   runManualButton.disabled = !selectedImageFile;
    runManualButton.textContent = "Run Manual Processing";

    updateManualSourcePreview();

    document.dispatchEvent(
        new Event("manual-image-changed")
    );

    [
        "manual-summary",
        "manual-result-grid",
        "manual-character-grid",
        "manual-parameters"
    ].forEach(id => {
        document.getElementById(id).replaceChildren();
    });

}


// READ PARAMETERS

function getManualParameters() {

    const fields = {
        gaussian_kernel: "manual-gaussian-kernel",
        gaussian_sigma: "manual-gaussian-sigma",
        unsharp_amount: "manual-unsharp-amount",
        hsv_equalization: "manual-hsv",
        sobel_kernel: "manual-sobel-kernel",
        canny_low: "manual-canny-low",
        canny_high: "manual-canny-high",
        closing_width: "manual-closing-width",
        closing_height: "manual-closing-height",
        closing_iterations: "manual-closing-iterations",
        min_area: "manual-min-area",
        max_area: "manual-max-area",
        min_aspect: "manual-min-aspect",
        max_aspect: "manual-max-aspect",
        max_angle: "manual-max-angle",
        threshold_method: "manual-threshold-method",
        global_threshold: "manual-global-threshold",
        adaptive_block: "manual-adaptive-block",
        adaptive_c: "manual-adaptive-c"
    };

    const parameters = {};

    Object.entries(fields).forEach(([key, id]) => {
        parameters[key] =
            document.getElementById(id).value;
    });

    parameters.candidate_index = 0;

    return parameters;

}


// DISPLAY INFORMATION

function displayManualInformation(containerId, items) {

    const container =
        document.getElementById(containerId);

    container.replaceChildren();

    items.forEach(([name, value]) => {

        const card = document.createElement("div");
        card.className = "parameter-item";

        const label = document.createElement("strong");
        label.textContent = name;

        const content = document.createElement("span");

        content.textContent =
            value === null || value === undefined
                ? "—"
                : Array.isArray(value)
                    ? value.join(", ")
                    : String(value);

        card.append(label, content);
        container.appendChild(card);

    });

}


// DISPLAY PROCESSING IMAGES

function displayManualImages(images) {

    const grid =
        document.getElementById("manual-result-grid");

    grid.replaceChildren();

    const stages = [
        ["original", "Original Image"],
        ["gaussian", "Gaussian Smoothing"],
        ["unsharp", "Unsharp Masking"],
        ["hsv", "HSV Processing"],
        ["grayscale", "Grayscale Conversion"],
        ["sobel_x", "Sobel X"],
        ["sobel_y", "Sobel Y"],
        ["sobel_magnitude", "Sobel Magnitude"],
        ["canny", "Canny Edge Detection"],
        ["closing", "Morphological Closing"],
        ["contours", "Contour Detection"],
        ["plate_candidates", "Plate Candidate Filtering"],
        ["plate_localization", "Plate Localization"],
        ["plate_crop", "Plate Cropping"],
        ["binary_plate", "Binary Segmentation"]
    ];

    stages.forEach(([key, title], index) => {

        const card = document.createElement("div");
        card.className = "result-card";

        const stage = document.createElement("span");
        stage.className = "stage-label";

        stage.textContent =
            "STAGE " + String(index + 1).padStart(2, "0");

        const heading = document.createElement("h3");
        heading.textContent = title;

        const preview = document.createElement("div");
        preview.className = "result-image";

        if (key === "plate_crop" ||
            key === "binary_plate") {

            preview.classList.add("plate-result");

        }

        if (images[key]) {

            const image = document.createElement("img");

            image.src = images[key];
            image.alt = title;

            preview.appendChild(image);

        } else {

            preview.textContent = "No result available.";

        }

        card.append(stage, heading, preview);
        grid.appendChild(card);

    });

}


// DISPLAY CHARACTERS

function displayManualCharacters(characters) {

    const grid =
        document.getElementById("manual-character-grid");

    grid.replaceChildren();

    if (characters.length === 0) {

        grid.textContent = "No characters segmented.";
        return;

    }

    characters.forEach((imageData, index) => {

        const card = document.createElement("div");
        card.className = "character-card";

        const preview = document.createElement("div");
        preview.className = "character-preview";

        const image = document.createElement("img");
        image.src = imageData;
        image.alt = "Character " + (index + 1);

        const label = document.createElement("span");
        label.className = "character-label";
        label.textContent = "Character " + (index + 1);

        preview.appendChild(image);
        card.append(preview, label);
        grid.appendChild(card);

    });

}


// RUN MANUAL PROCESSING

async function runManualProcessing() {

    if (!selectedImageFile) {
        return;
    }

    if (!document.getElementById("manual-form")
        .reportValidity()) {

        return;

    }

    const requestId = ++manualRequestId;

    runManualButton.disabled = true;
    runManualButton.textContent = "Processing...";

    manualStatus.hidden = false;
    manualStatus.className = "processing-status loading";
    manualStatus.textContent =
        "Applying selected processing parameters...";

    const formData = new FormData();

    formData.append("image", selectedImageFile);

    Object.entries(getManualParameters()).forEach(
        ([key, value]) => {
            formData.append(key, value);
        }
    );

    try {

        const response = await fetch("/api/manual", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (requestId !== manualRequestId) {
            return;
        }

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "Processing failed."
            );

        }

        displayManualInformation("manual-summary", [

            ["Detection Status",
                data.plate_found
                    ? "Candidate Found"
                    : "Not Found"],

            ["Detected Contours", data.contour_count],

            ["Plate Candidates", data.candidate_count],

            ["Selected Candidate", data.best_candidate_index],

            ["Character Count", data.character_count],

            ["Segmentation Score",
                data.segmentation_score === null
                    ? "—"
                    : data.segmentation_score + " / 100"],

            ["Processing Time",
                data.processing_time + " s"]

        ]);

        displayManualImages(data.images);

        updateManualLivePreview(data.images);

        displayManualCharacters(data.characters);

        displayManualInformation(
            "manual-parameters",
            Object.entries(data.parameters).map(
                ([key, value]) => [
                    key.replaceAll("_", " "),
                    value
                ]
            )
        );

        manualPlaceholder.hidden = true;
        manualResults.hidden = false;

        const hasCharacters =
            data.plate_found && data.character_count > 0;

        manualStatus.className =
            hasCharacters
                ? "processing-status success"
                : "processing-status error";

        manualStatus.textContent =
            !data.plate_found
                ? "No plate candidate found."
                : !hasCharacters
                    ? "Candidate found, but no characters segmented."
                    : "Manual processing completed. Review the results.";

    } catch (error) {

        if (requestId === manualRequestId) {

            manualStatus.className =
                "processing-status error";

            manualStatus.textContent = error.message;

        }

    } finally {

        if (requestId === manualRequestId) {

            runManualButton.disabled = !selectedImageFile;

            runManualButton.textContent =
                "Run Manual Processing";

        }

    }

}


// BUTTON EVENT

runManualButton.addEventListener(
    "click",
    runManualProcessing
);

resetManualResults();

// ==========================================
// MANUAL THRESHOLD CONTROLS
// ==========================================

const manualThresholdMethod =
    document.getElementById("manual-threshold-method");

const manualGlobalControls =
    document.getElementById("manual-global-controls");

const manualAdaptiveControls =
    document.getElementById("manual-adaptive-controls");

const manualOtsuDescription =
    document.getElementById("manual-otsu-description");

const manualForm =
    document.getElementById("manual-form");


function updateManualThresholdControls() {

    const method = manualThresholdMethod.value;

    manualGlobalControls.hidden =
        method !== "global";

    manualAdaptiveControls.hidden =
        method !== "adaptive";

    manualOtsuDescription.hidden =
        method !== "otsu";

    manualGlobalControls
        .querySelectorAll("input")
        .forEach(input => {

            input.disabled = method !== "global";

        });

    manualAdaptiveControls
        .querySelectorAll("input")
        .forEach(input => {

            input.disabled = method !== "adaptive";

        });

}


manualThresholdMethod.addEventListener(
    "change",
    updateManualThresholdControls
);


manualForm.addEventListener("reset", () => {

    setTimeout(updateManualThresholdControls, 0);

});


manualForm.addEventListener("submit", event => {

    event.preventDefault();

});


updateManualThresholdControls();

// ==========================================
// SIMPLIFIED MANUAL INTERFACE
// ==========================================

function initializeSimplifiedManualInterface() {

    const form = document.getElementById("manual-form");

    const originalGrid =
        form.querySelector(".manual-control-grid");

    if (document.getElementById("manual-basic-workspace")) {
        return;
    }

    // CREATE WORKSPACE

    const workspace = document.createElement("div");

    workspace.id = "manual-basic-workspace";
    workspace.className = "manual-workspace";

    workspace.innerHTML = `
        <div class="manual-basic-panel">
            <h3>Basic Settings</h3>

            <div class="manual-basic-grid"
                 id="manual-basic-grid">
            </div>
        </div>

        <div class="manual-source-panel">

            <h3>Original Vehicle Image</h3>

            <div class="manual-source-preview">

                <img id="manual-source-image"
                     alt="Selected vehicle image"
                     hidden>

                <span id="manual-source-message">
                    No image selected
                </span>

            </div>

        </div>
    `;

    originalGrid.before(workspace);

    const basicGrid =
        document.getElementById("manual-basic-grid");


    // ENHANCEMENT PROFILE

    const profileCard = document.createElement("div");

    profileCard.className =
        "manual-basic-card manual-profile-card";

    profileCard.innerHTML = `
        <h3>Image Enhancement</h3>

        <div class="control-group">

            <label for="manual-enhancement-profile">
                Enhancement Profile
            </label>

            <select id="manual-enhancement-profile">

                <option value="default">Default</option>

                <option value="stronger">
                    Stronger Smoothing
                </option>

                <option value="reduced">
                    Reduced Sharpening
                </option>

                <option value="without_hsv">
                    Without HSV Equalization
                </option>

                <option value="custom">
                    Custom Settings
                </option>

            </select>

        </div>
    `;

    basicGrid.appendChild(profileCard);


    // CREATE BASIC CONTROL CARDS

    function createBasicCard(title, ids) {

        const card = document.createElement("div");

        card.className = "manual-basic-card";

        const heading = document.createElement("h3");

        heading.textContent = title;

        card.appendChild(heading);

        ids.forEach(id => {

            const field = document.getElementById(id);

            card.appendChild(
                field.closest(".control-group")
            );

        });

        basicGrid.appendChild(card);

    }


    // CANNY SETTINGS

    createBasicCard("Canny Edge Detection", [
        "manual-canny-low",
        "manual-canny-high"
    ]);


    // MORPHOLOGICAL SETTINGS

    createBasicCard("Morphological Closing", [
        "manual-closing-width",
        "manual-closing-height"
    ]);


    // THRESHOLDING SETTINGS

    const thresholdCard = document
        .getElementById("manual-threshold-method")
        .closest(".control-card");

    thresholdCard.style.gridColumn = "1 / -1";

    basicGrid.appendChild(thresholdCard);


    // ADVANCED SETTINGS

    const advanced = document.createElement("details");

    advanced.className = "manual-advanced-settings";

    const summary = document.createElement("summary");

    summary.textContent = "Advanced Settings";

    advanced.appendChild(summary);

    originalGrid.before(advanced);

    advanced.appendChild(originalGrid);


    // CONVERT KERNEL SELECTS TO SLIDERS

    [
        ["manual-gaussian-kernel", 3, 9, 2],
        ["manual-sobel-kernel", 3, 7, 2]

    ].forEach(([id, min, max, step]) => {

        const oldInput = document.getElementById(id);

        if (oldInput.tagName !== "SELECT") {
            return;
        }

        const slider = document.createElement("input");

        slider.type = "range";
        slider.id = id;

        slider.min = min;
        slider.max = max;
        slider.step = step;

        slider.defaultValue = "3";
        slider.value = oldInput.value;

        oldInput.replaceWith(slider);

    });


    // CONVERT NUMERIC INPUTS TO SLIDERS

    form.querySelectorAll('input[type="number"]')
        .forEach(input => {

            input.type = "range";

        });


    // DISPLAY SLIDER VALUES

    form.querySelectorAll('input[type="range"]')
        .forEach(slider => {

            const group = slider.closest(".control-group");

            if (group.querySelector(".slider-heading")) {
                return;
            }

            const label = group.querySelector("label");

            const heading = document.createElement("div");

            heading.className = "slider-heading";

            const value = document.createElement("span");

            value.className = "slider-value";

            label.before(heading);

            heading.append(label, value);

            const range = document.createElement("div");

            range.className = "slider-range";

            const minimum = document.createElement("span");

            minimum.textContent = slider.min;

            const maximum = document.createElement("span");

            maximum.textContent = slider.max;

            range.append(minimum, maximum);

            slider.after(range);

            function updateValue() {

                value.textContent = slider.value;

            }

            slider.addEventListener("input", updateValue);

            slider.addEventListener("change", updateValue);

            form.addEventListener("reset", () => {

                setTimeout(updateValue, 0);

            });

            updateValue();

        });


    // ENHANCEMENT PROFILES

    const presets = {

        default: [3, 1.0, 1.0, "true"],

        stronger: [5, 1.2, 1.0, "true"],

        reduced: [3, 1.0, 0.5, "true"],

        without_hsv: [3, 1.0, 1.0, "false"]

    };

    const fields = [

        document.getElementById("manual-gaussian-kernel"),

        document.getElementById("manual-gaussian-sigma"),

        document.getElementById("manual-unsharp-amount"),

        document.getElementById("manual-hsv")

    ];

    const profile = document.getElementById(
        "manual-enhancement-profile"
    );

    profile.addEventListener("change", () => {

        const values = presets[profile.value];

        if (!values) {
            return;
        }

        fields.forEach((field, index) => {

            field.value = values[index];

        });

        fields.forEach(field => {

            field.dispatchEvent(new Event("input"));

        });

    });


    function synchronizeProfile() {

        const current = [

            Number(fields[0].value),

            Number(fields[1].value),

            Number(fields[2].value),

            fields[3].value

        ];

        const matched = Object.keys(presets).find(key =>

            presets[key].every(
                (value, index) => value === current[index]
            )

        );

        profile.value = matched || "custom";

    }

    fields.forEach(field => {

        field.addEventListener("input", synchronizeProfile);

        field.addEventListener("change", synchronizeProfile);

    });

    form.addEventListener("reset", () => {

        setTimeout(synchronizeProfile, 0);

    });

    synchronizeProfile();

}


// ==========================================
// ORIGINAL IMAGE PREVIEW
// ==========================================

function updateManualSourcePreview() {

    const preview =
        document.getElementById("manual-source-image");

    const message =
        document.getElementById("manual-source-message");

    if (!preview || !message) {
        return;
    }

    if (selectedImageFile && imageObjectURL) {

        preview.src = imageObjectURL;

        preview.hidden = false;
        message.hidden = true;

    } else {

        preview.removeAttribute("src");

        preview.hidden = true;
        message.hidden = false;

    }

}


// INITIALIZE SIMPLIFIED INTERFACE

initializeSimplifiedManualInterface();

updateManualSourcePreview();

// ==========================================
// LIVE MANUAL PROCESSING
// ==========================================

let manualLiveTimer = null;
let manualLiveBusy = false;
let manualLivePending = false;
let manualLiveImages = {};


// ==========================================
// CREATE LIVE PREVIEW PANEL
// ==========================================

function initializeManualLivePreview() {

    const sourcePanel =
        document.querySelector(".manual-source-panel");

    const panel = document.createElement("div");

    panel.className = "manual-live-panel";

    panel.innerHTML = `

        <h3>Live Processing Preview</h3>

        <div class="control-group">

            <select id="manual-live-stage">

                <option value="gaussian">
                    Gaussian Smoothing
                </option>

                <option value="unsharp">
                    Unsharp Masking
                </option>

                <option value="hsv">
                    HSV Processing
                </option>

                <option value="grayscale">
                    Grayscale Conversion
                </option>

                <option value="sobel_x">
                    Sobel X
                </option>

                <option value="sobel_y">
                    Sobel Y
                </option>

                <option value="sobel_magnitude">
                    Sobel Magnitude
                </option>

                <option value="canny">
                    Canny Edge Detection
                </option>

                <option value="closing">
                    Morphological Closing
                </option>

                <option value="contours">
                    Contour Detection
                </option>

                <option value="plate_candidates">
                    Plate Candidates
                </option>

                <option value="plate_localization">
                    Plate Localization
                </option>

                <option value="plate_crop">
                    Plate Cropping
                </option>

                <option value="binary_plate" selected>
                    Binary Segmentation
                </option>

            </select>

        </div>

        <div class="manual-live-preview">

            <img id="manual-live-image"
                 alt="Live processing result"
                 hidden>

            <span id="manual-live-message">
                No processing result
            </span>

        </div>

        <div class="manual-live-status"
             id="manual-live-status">

            Live Processing Enabled

        </div>

    `;

    sourcePanel.appendChild(panel);

    document.getElementById("manual-live-stage")
        .addEventListener("change", renderManualLivePreview);

}


// ==========================================
// DISPLAY SELECTED PROCESSING STAGE
// ==========================================

function renderManualLivePreview() {

    const stage =
        document.getElementById("manual-live-stage").value;

    const image =
        document.getElementById("manual-live-image");

    const message =
        document.getElementById("manual-live-message");

    const imageData = manualLiveImages[stage];

    if (imageData) {

        image.src = imageData;
        image.hidden = false;
        message.hidden = true;

    } else {

        image.removeAttribute("src");
        image.hidden = true;
        message.hidden = false;

    }

}


function updateManualLivePreview(images) {

    manualLiveImages = images || {};

    renderManualLivePreview();

}


// ==========================================
// SCHEDULE LIVE PROCESSING
// ==========================================

function scheduleManualLiveProcessing() {

    const manualPage =
        document.getElementById("manual");

    if (!selectedImageFile || manualPage.hidden) {
        return;
    }

    // Invalidate outdated processing responses

    manualRequestId++;

    manualLivePending = true;

    clearTimeout(manualLiveTimer);

    document.getElementById(
        "manual-live-status"
    ).textContent = "Updating processing results...";

    manualLiveTimer = setTimeout(
        executeManualLiveProcessing,
        400
    );

}


// ==========================================
// EXECUTE LIVE PROCESSING
// ==========================================

async function executeManualLiveProcessing() {

    manualLiveTimer = null;

    if (manualLiveBusy || !manualLivePending) {
        return;
    }

    if (!selectedImageFile ||
        document.getElementById("manual").hidden) {

        manualLivePending = false;

        return;

    }

    manualLivePending = false;
    manualLiveBusy = true;

    try {

        await runManualProcessing();

    } finally {

        manualLiveBusy = false;

        if (manualLivePending) {

            if (manualLiveTimer === null) {

                manualLiveTimer = setTimeout(
                    executeManualLiveProcessing,
                    400
                );

            }

        } else if (selectedImageFile) {

            document.getElementById(
                "manual-live-status"
            ).textContent =
                manualStatus.textContent;

        }

    }

}


// ==========================================
// INITIALIZE LIVE PROCESSING
// ==========================================

initializeManualLivePreview();


// Hide the original Run Processing button

runManualButton.hidden = true;


// Slider movement

document.getElementById("manual-form")
    .addEventListener("input", event => {

        if (event.target.matches('input[type="range"]')) {

            scheduleManualLiveProcessing();

        }

    });


// Dropdown changes

document.getElementById("manual-form")
    .addEventListener("change", event => {

        if (event.target.matches("select")) {

            scheduleManualLiveProcessing();

        }

    });


// Reset parameters

document.getElementById("manual-form")
    .addEventListener("reset", () => {

        setTimeout(scheduleManualLiveProcessing, 0);

    });


// Start processing when opening Manual Mode

document.querySelectorAll(
    '[data-page="manual"], [data-target="manual"]'
).forEach(button => {

    button.addEventListener("click", () => {

        scheduleManualLiveProcessing();

    });

});


// Clear results when changing the source image

document.addEventListener("manual-image-changed", () => {

    clearTimeout(manualLiveTimer);

    manualLiveTimer = null;
    manualLivePending = false;

    updateManualLivePreview({});

    document.getElementById(
        "manual-live-status"
    ).textContent = "Live Processing Enabled";

    scheduleManualLiveProcessing();

});

// ==========================================
// MOBILE CAMERA SCANNER
// ==========================================

const phoneLayout = window.matchMedia(
    "(max-width: 768px), (max-width: 1024px) and (pointer: coarse)"
);
const scanner = document.getElementById("scanner");
const video = document.getElementById("scan-video");
const scanToggle = document.getElementById("scan-toggle");
const scanStatus = document.getElementById("scan-status");
const scanResult = document.getElementById("scan-result");
const scanBox = document.getElementById("scan-box");
const scanCharacters = document.getElementById("scan-characters");
const scanPlate = document.getElementById("scan-plate");
const scanBinary = document.getElementById("scan-binary");

let cameraSession = null;

function resetScanResult() {
    scanBox.setAttribute("points", "");
    scanResult.hidden = true;
    scanPlate.removeAttribute("src");
    scanBinary.removeAttribute("src");
    scanCharacters.replaceChildren();
}

function stopScanner(message, keepResult = false) {
    const session = cameraSession;
    cameraSession = null;
    if (session) {
        clearTimeout(session.timer);
        clearTimeout(session.timeout);
        session.controller.abort();
        session.stream?.getTracks().forEach(track => track.stop());
    }
    video.srcObject = null;
    scanBox.setAttribute("points", "");
    if (!keepResult) resetScanResult();
    scanToggle.textContent = "Start camera";
    scanStatus.textContent = message;
}

function setScanStatus(message) {
    if (scanStatus.textContent !== message) scanStatus.textContent = message;
}

// A response belongs to the orientation and dimensions used to capture it.
function resetViewfinder() {
    if (!cameraSession) return;
    cameraSession.view++;
    resetScanResult();
    setScanStatus("Scanning… Center the plate and hold steady.");
}

video?.addEventListener("resize", resetViewfinder);
window.addEventListener("orientationchange", resetViewfinder);

function displayScan(data) {
    if (!data.plate_found) {
        resetScanResult();
        setScanStatus("Scanning… Center the plate and hold steady.");
        return;
    }

    scanBox.setAttribute("points", data.box.map(([x, y]) =>
        (x * 1000) + "," + (y * 1000)
    ).join(" "));
    scanPlate.src = data.plate_crop;
    scanBinary.src = data.binary_plate;
    document.getElementById("scan-time").textContent =
        Math.round(data.processing_time * 1000) + " ms";
    document.getElementById("scan-count").textContent =
        "Character regions (" + data.characters.length + ")";
    scanCharacters.replaceChildren(...data.characters.map((src, index) => {
        const image = new Image();
        image.src = src;
        image.alt = "Region " + (index + 1);
        return image;
    }));
    scanResult.hidden = false;
    setScanStatus("Candidate found. Scanning continues.");
}

// Match the center crop of the 16:9 video element, including portrait cameras.
function previewFrame(canvas) {
    const width = Math.min(video.videoWidth, video.videoHeight * 16 / 9);
    const height = width * 9 / 16;
    const outputWidth = Math.min(640, Math.floor(width));
    if (canvas.width !== outputWidth || canvas.height !== Math.round(outputWidth * 9 / 16)) {
        canvas.width = outputWidth;
        canvas.height = Math.round(outputWidth * 9 / 16);
    }
    canvas.getContext("2d").drawImage(video,
        (video.videoWidth - width) / 2, (video.videoHeight - height) / 2,
        width, height, 0, 0, canvas.width, canvas.height
    );
    return new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.88));
}

async function scanNextFrame(session) {
    if (session !== cameraSession) return;
    try {
        if (video.readyState >= 2 && video.videoWidth && video.videoHeight &&
            !video.paused && video.currentTime !== session.lastFrame) {
            session.lastFrame = video.currentTime;
            session.lastUpdate = performance.now();
            const view = session.view;
            const frame = await previewFrame(session.canvas);
            if (session !== cameraSession) return;
            if (!frame) throw new Error("Camera frame unavailable");
            const form = new FormData();
            form.append("image", frame, "preview.jpg");
            session.timeout = setTimeout(() => session.controller.abort(), 15000);
            const response = await fetch("/api/scan", {
                method: "POST",
                body: form,
                signal: session.controller.signal
            });
            const data = await response.json();
            clearTimeout(session.timeout);
            if (session !== cameraSession) return;
            if (!response.ok || !data.success) throw new Error("Scan failed");
            if (view === session.view) displayScan(data);
            session.lastUpdate = performance.now();
        } else if (performance.now() - session.lastUpdate > 6000) {
            stopScanner("Camera paused. Tap Start camera to resume.");
            return;
        }
        // Sample only after the previous response. Never queue video frames.
        session.timer = setTimeout(() => scanNextFrame(session), 250);
    } catch (error) {
        if (session === cameraSession) {
            stopScanner("Scan interrupted. Check the server and restart the camera.");
        }
    }
}

async function startScanner() {
    if (cameraSession || scanner.hidden || !phoneLayout.matches || document.hidden) return;
    resetScanResult();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        stopScanner("Live scanning needs HTTPS and camera support. You can use Image Upload.");
        return;
    }

    const session = {
        controller: new AbortController(),
        canvas: document.createElement("canvas"),
        view: 0
    };
    cameraSession = session;
    scanToggle.textContent = "Stop camera";
    scanStatus.textContent = "Opening the camera…";
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: "environment" } },
            audio: false
        });
        if (session !== cameraSession) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        session.stream = stream;
        stream.getVideoTracks()[0].addEventListener("ended", () => {
            if (session === cameraSession) stopScanner("Camera disconnected.");
        });
        // Keep playback inline, including Safari after a permission prompt.
        video.muted = true;
        video.playsInline = true;
        video.srcObject = stream;
        session.timeout = setTimeout(() => {
            if (session === cameraSession) stopScanner("No video. Tap Start camera to retry.");
        }, 10000);
        await video.play();
        clearTimeout(session.timeout);
        if (session !== cameraSession) return;
        session.lastUpdate = performance.now();
        setScanStatus("Scanning… Center the plate and hold steady.");
        scanNextFrame(session);
    } catch (error) {
        if (session !== cameraSession) return;
        stopScanner(error.name === "NotAllowedError"
            ? "Allow camera access in your browser or use Image Upload."
            : "Camera unavailable. Close other camera apps or use Image Upload.");
    }
}

scanToggle?.addEventListener("click", () => {
    if (cameraSession) {
        stopScanner("Camera stopped.", true);
    } else {
        startScanner();
    }
});

function pauseCamera() {
    if (cameraSession) stopScanner("Camera paused. Restart when ready.");
}

document.addEventListener("visibilitychange", () => {
    if (document.hidden) pauseCamera();
});
window.addEventListener("pagehide", pauseCamera);
configurePicker();
phoneLayout.addEventListener("change", () => {
    configurePicker();
    if (!scanner.hidden) {
        pauseCamera();
        if (phoneLayout.matches) showPage("upload");
    } else if (phoneLayout.matches &&
               !["upload", "automatic", "manual"].includes(document.querySelector(".page:not([hidden])")?.id)) {
        showPage("upload");
    }
});

// ==========================================
// SINGLE-PLATE RECOGNITION
// ==========================================

const singleplateInput = document.getElementById("singleplate-input");
const singleplateBrowse = document.getElementById("singleplate-browse");
const singleplateRun = document.getElementById("singleplate-run");
const singleplateName = document.getElementById("singleplate-name");
const singleplateStatus = document.getElementById("singleplate-status");
const singleplateResults = document.getElementById("singleplate-results");
const singleplateAnnotated = document.getElementById("singleplate-annotated");
const singleplateSummary = document.getElementById("singleplate-summary");
const singleplateCards = document.getElementById("singleplate-cards");
const singleplateLogBody = document.getElementById("singleplate-log-body");

let singleplateFile = null;
let singleplateRequestId = 0;

function setSingleplateStatus(message, type = "") {
    singleplateStatus.textContent = message;
    singleplateStatus.className = type ? "processing-status " + type : "";
}

function createTextElement(tag, text, className = "") {
    const element = document.createElement(tag);
    element.textContent = text;
    if (className) {
        element.className = className;
    }
    return element;
}

function renderSingleplatePlates(data) {

    singleplateCards.replaceChildren();

    if (data.plate_count === 0) {
        singleplateSummary.textContent =
            "No valid plate was found in this image.";
    } else {
        singleplateSummary.textContent =
            data.plate_count + " plate(s) detected in " +
            data.processing_time.toFixed(2) + " seconds.";
    }

    data.plates.forEach(plate => {

        const card = document.createElement("div");
        card.className = "plate-card";

        card.appendChild(createTextElement(
            "h3", "Plate: " + plate.plate_number
        ));

        card.appendChild(createTextElement(
            "p",
            "Confidence " + (plate.confidence * 100).toFixed(1) + "%" +
            " | Valid format: " + (plate.valid_format ? "yes" : "no") +
            " | Characters: " + plate.character_count
        ));

        const characterLine = document.createElement("p");
        plate.characters.forEach(item => {
            characterLine.appendChild(createTextElement(
                "span",
                item.character + " (" +
                (item.confidence * 100).toFixed(0) + "%) "
            ));
        });
        card.appendChild(characterLine);

        singleplateCards.appendChild(card);
    });

    singleplateResults.hidden = false;
}

async function loadSingleplateLog() {

    try {

        const response = await fetch("/api/singleplate/log");
        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error("Log could not be loaded.");
        }

        singleplateLogBody.replaceChildren();

        if (data.rows.length === 0) {
            const row = document.createElement("tr");
            row.appendChild(createTextElement(
                "td", "No detections logged yet.", ""
            ));
            row.firstChild.colSpan = 5;
            singleplateLogBody.appendChild(row);
            return;
        }

        data.rows.forEach(item => {

            const row = document.createElement("tr");

            row.appendChild(createTextElement("td", item.timestamp));
            row.appendChild(createTextElement("td", item.image));
            row.appendChild(createTextElement(
                "td", item.plate_number || "(none)"
            ));
            row.appendChild(createTextElement(
                "td", item.confidence
            ));
            row.appendChild(createTextElement(
                "td", item.valid_format === "True" ? "yes" : "no"
            ));

            singleplateLogBody.appendChild(row);
        });

    } catch (error) {

        singleplateLogBody.replaceChildren();
        const row = document.createElement("tr");
        const cell = createTextElement(
            "td", "Could not load the plate log."
        );
        cell.colSpan = 5;
        row.appendChild(cell);
        singleplateLogBody.appendChild(row);
    }
}

singleplateBrowse.addEventListener("click", () => {
    singleplateInput.click();
});

singleplateInput.addEventListener("change", () => {

    const file = singleplateInput.files[0];
    singleplateInput.value = "";

    if (!file) {
        return;
    }

    if (!allowedExtensions.includes(file.name.split(".").pop().toLowerCase())) {
        setSingleplateStatus("Unsupported image format.", "error");
        return;
    }

    if (file.size > 20 * 1024 * 1024) {
        setSingleplateStatus("Image size must not exceed 20 MB.", "error");
        return;
    }

    singleplateFile = file;
    singleplateName.textContent = file.name;
    singleplateRun.disabled = false;
    setSingleplateStatus("");
    singleplateResults.hidden = true;
});

singleplateRun.addEventListener("click", async () => {

    if (!singleplateFile) {
        setSingleplateStatus("Please choose an image first.", "error");
        return;
    }

    const requestId = ++singleplateRequestId;
    const currentFile = singleplateFile;

    singleplateRun.disabled = true;
    singleplateResults.hidden = true;
    setSingleplateStatus(
        "Scanning plate candidates. This can take a minute on a large photo.",
        "loading"
    );

    const formData = new FormData();
    formData.append("image", currentFile);

    try {

        const response = await fetch("/api/singleplate", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (requestId !== singleplateRequestId) {
            return;
        }

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Single-plate processing failed.");
        }

        singleplateAnnotated.src = data.annotated_image;
        renderSingleplatePlates(data);
        setSingleplateStatus("Done. Results are logged below.", "success");
        loadSingleplateLog();

    } catch (error) {

        if (requestId === singleplateRequestId) {
            setSingleplateStatus(error.message, "error");
        }

    } finally {

        if (requestId === singleplateRequestId) {
            singleplateRun.disabled = false;
        }
    }
});

document.querySelector('[data-page="singleplate"]').addEventListener("click", () => {
    loadSingleplateLog();
});

showPage(phoneLayout.matches ? "upload" : "dashboard");
