"""
Main entry point for the ALPR application.

The original application routes are kept in alpr_application.py.
When this file is run directly, run_feature_gui registers the
feature-extraction endpoint and display on the same Flask app.
"""

from alpr_application import *


if __name__ == "__main__":
    # Register the feature-extraction GUI on the existing Flask app.
    import run_feature_gui

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )