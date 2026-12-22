"""
Launch the existing ALPR application with a feature-extraction
results section on the Automatic Processing page.

This launcher:
1. Uses the existing Flask application from app.py.
2. Adds an endpoint for extracting features from segmented characters.
3. Adds a Feature Extraction Results section to the existing webpage.

It does not change the original app.py, HTML, or JavaScript files.
"""

import base64
import binascii

import cv2
import numpy as np

from flask import jsonify, request

from app import app
from modules.feature_extraction import extract_features_from_characters


# The original automatic-processing response sends character images
# as PNG data URLs. Limit the number accepted by this endpoint.
MAX_CHARACTER_IMAGES = 30

# Limit each encoded character image to a reasonable size.
MAX_ENCODED_IMAGE_LENGTH = 2_000_000


@app.route("/api/feature-extraction", methods=["POST"])
def feature_extraction_api():
    """
    Receive segmented character images and return feature results.
    """

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify(
            success=False,
            error="Expected a JSON object."
        ), 400

    character_data_urls = payload.get("characters")

    if not isinstance(character_data_urls, list):
        return jsonify(
            success=False,
            error="Characters must be provided as a list."
        ), 400

    if len(character_data_urls) > MAX_CHARACTER_IMAGES:
        return jsonify(
            success=False,
            error="Too many character images were provided."
        ), 400

    if not character_data_urls:
        return jsonify(
            success=True,
            features=[]
        )

    character_images = []

    try:
        for index, data_url in enumerate(character_data_urls):

            if not isinstance(data_url, str):
                raise ValueError(
                    f"Character {index + 1} is not a valid image string."
                )

            if len(data_url) > MAX_ENCODED_IMAGE_LENGTH:
                raise ValueError(
                    f"Character {index + 1} is too large."
                )

            prefix = "data:image/png;base64,"

            if not data_url.startswith(prefix):
                raise ValueError(
                    f"Character {index + 1} is not a PNG data URL."
                )

            encoded_image = data_url[len(prefix):]

            image_bytes = base64.b64decode(
                encoded_image,
                validate=True
            )

            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            )

            character_image = cv2.imdecode(
                image_array,
                cv2.IMREAD_GRAYSCALE
            )

            if character_image is None:
                raise ValueError(
                    f"Character {index + 1} could not be decoded."
                )

            character_images.append(character_image)

        features = extract_features_from_characters(character_images)

        return jsonify(
            success=True,
            features=features
        )

    except (ValueError, TypeError, binascii.Error) as error:
        return jsonify(
            success=False,
            error=str(error)
        ), 400


FEATURE_GUI_SCRIPT = r"""
<script>
(function () {
    "use strict";

    const originalFetch = window.fetch.bind(window);
    let automaticRequestNumber = 0;

    function getOrCreateFeatureSection() {
        const characterGrid = document.getElementById(
            "automatic-character-grid"
        );

        if (!characterGrid) {
            return null;
        }

        let section = document.getElementById(
            "feature-extraction-results"
        );

        if (section) {
            return section;
        }

        const characterPanel = characterGrid.closest(
            ".content-panel"
        );

        if (!characterPanel) {
            return null;
        }

        section = document.createElement("section");
        section.id = "feature-extraction-results";

        const heading = document.createElement("h2");
        heading.className = "section-title results-heading";
        heading.textContent = "Feature Extraction Results";

        const panel = document.createElement("div");
        panel.className = "content-panel";
        panel.id = "feature-extraction-panel";

        section.appendChild(heading);
        section.appendChild(panel);

        characterPanel.insertAdjacentElement(
            "afterend",
            section
        );

        return section;
    }

    function getPanel() {
        const section = getOrCreateFeatureSection();

        if (!section) {
            return null;
        }

        return section.querySelector(
            "#feature-extraction-panel"
        );
    }

    function showMessage(message) {
        const panel = getPanel();

        if (!panel) {
            return;
        }

        panel.replaceChildren();

        const text = document.createElement("p");
        text.textContent = message;

        panel.appendChild(text);
    }

    function addDetail(parent, label, value) {
        const row = document.createElement("p");
        row.style.margin = "6px 0";
        row.style.fontSize = "14px";

        const title = document.createElement("strong");
        title.textContent = label + ": ";

        row.appendChild(title);
        row.appendChild(document.createTextNode(value));

        parent.appendChild(row);
    }

    function displayFeatures(characters, features) {
        const panel = getPanel();

        if (!panel) {
            return;
        }

        panel.replaceChildren();

        const explanation = document.createElement("p");
        explanation.textContent =
            "These values describe each segmented character region. " +
            "Character recognition is a separate step.";

        panel.appendChild(explanation);

        const grid = document.createElement("div");

        grid.style.display = "grid";
        grid.style.gridTemplateColumns =
            "repeat(auto-fit, minmax(220px, 1fr))";
        grid.style.gap = "16px";
        grid.style.marginTop = "16px";

        features.forEach(function (feature, index) {
            const card = document.createElement("div");

            card.style.border = "1px solid #dbe3ef";
            card.style.borderRadius = "10px";
            card.style.padding = "16px";
            card.style.background = "#f8fafc";

            const title = document.createElement("h3");
            title.textContent = "Character region " + (index + 1);
            title.style.margin = "0 0 12px";

            const image = document.createElement("img");
            image.src = characters[index];
            image.alt = "Segmented character region " + (index + 1);
            image.style.width = "64px";
            image.style.height = "80px";
            image.style.objectFit = "contain";
            image.style.background = "#000";
            image.style.borderRadius = "6px";
            image.style.display = "block";
            image.style.marginBottom = "12px";

            card.appendChild(title);
            card.appendChild(image);

            addDetail(
                card,
                "Aspect ratio",
                Number(feature.aspect_ratio).toFixed(3)
            );

            addDetail(
                card,
                "Foreground density",
                Number(feature.foreground_density).toFixed(3)
            );

            addDetail(
                card,
                "Enclosed holes",
                String(feature.hole_count)
            );

            addDetail(
                card,
                "Feature vector length",
                String(feature.feature_vector.length)
            );

            const zoneTitle = document.createElement("p");
            zoneTitle.textContent = "4 × 4 zoning values";
            zoneTitle.style.fontWeight = "bold";
            zoneTitle.style.fontSize = "14px";
            zoneTitle.style.margin = "12px 0 6px";

            const zoneGrid = document.createElement("div");

            zoneGrid.style.display = "grid";
            zoneGrid.style.gridTemplateColumns = "repeat(4, 1fr)";
            zoneGrid.style.gap = "4px";

            feature.zoning_features.forEach(function (value) {
                const cell = document.createElement("div");

                cell.textContent = Number(value).toFixed(2);
                cell.style.textAlign = "center";
                cell.style.padding = "5px 2px";
                cell.style.fontSize = "12px";
                cell.style.borderRadius = "4px";
                cell.style.background = "#e5edf8";

                zoneGrid.appendChild(cell);
            });

            card.appendChild(zoneTitle);
            card.appendChild(zoneGrid);
            grid.appendChild(card);
        });

        panel.appendChild(grid);
    }

    function isAutomaticRequest(input) {
        let url;

        if (typeof input === "string") {
            url = input;
        } else if (input && typeof input.url === "string") {
            url = input.url;
        } else {
            return false;
        }

        try {
            const parsed = new URL(url, window.location.href);

            return (
                parsed.origin === window.location.origin &&
                parsed.pathname === "/api/automatic"
            );

        } catch (error) {
            return false;
        }
    }

    async function processAutomaticResponse(response, requestNumber) {
        try {
            const result = await response.clone().json();

            if (requestNumber !== automaticRequestNumber) {
                return;
            }

            if (
                !response.ok ||
                !result.success ||
                !result.plate_found ||
                !Array.isArray(result.characters) ||
                result.characters.length === 0
            ) {
                showMessage(
                    "No character regions were available for feature extraction."
                );
                return;
            }

            showMessage("Extracting features from character regions...");

            const featureResponse = await originalFetch(
                "/api/feature-extraction",
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        characters: result.characters
                    })
                }
            );

            const featureResult = await featureResponse.json();

            if (requestNumber !== automaticRequestNumber) {
                return;
            }

            if (!featureResponse.ok || !featureResult.success) {
                throw new Error(
                    featureResult.error || "Feature extraction failed."
                );
            }

            displayFeatures(
                result.characters,
                featureResult.features
            );

        } catch (error) {
            if (requestNumber === automaticRequestNumber) {
                showMessage(
                    "Unable to display features: " + error.message
                );
            }
        }
    }

    window.fetch = function (input, options) {
        if (!isAutomaticRequest(input)) {
            return originalFetch(input, options);
        }

        const requestNumber = ++automaticRequestNumber;

        showMessage("Waiting for automatic processing...");

        return originalFetch(input, options).then(function (response) {
            processAutomaticResponse(response, requestNumber);

            return response;
        }).catch(function (error) {
            if (requestNumber === automaticRequestNumber) {
                showMessage(
                    "Automatic processing failed. Please try again."
                );
            }

            throw error;
        });
    };
})();
</script>
"""


@app.after_request
def add_feature_gui(response):
    """
    Insert the feature display script into the existing home page.
    """

    if (
        request.path != "/"
        or response.status_code != 200
        or response.mimetype != "text/html"
    ):
        return response

    html = response.get_data(as_text=True)

    if "</head>" not in html:
        return response

    html = html.replace(
        "</head>",
        FEATURE_GUI_SCRIPT + "\n</head>",
        1
    )

    response.set_data(html)

    return response


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )