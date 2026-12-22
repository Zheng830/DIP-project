# ALPR Smart Entrance System — GUI prototype

This folder is a standalone Flask web interface; it does not modify the original DIP project. No image-processing algorithms, recognition models, or uploaded-image server processing are included.

## Run in Visual Studio Code

Open this folder, then run in the integrated terminal:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000/ in a browser. Stop with Ctrl+C.

## Test the prototype

- Select multiple images or use the example images. Upload previews stay in the browser.
- Automatic mode ignores all manual settings.
- Manual mode reveals the five DIP modules, with adjustable settings for the first three.
- Canny Low and High use independent side-by-side sliders and numeric inputs with a 0–255 range.
- Start Recognition simulates progress and displays example results only; user-uploaded images are marked Not analyzed.
- View details records the selected configuration. Actual image outputs and evaluation metrics are not implemented.

## Future integration

Add `pipeline.py` and five independent Python modules when the team's algorithm implementations are ready. The GUI parameter names and options are provisional and must be checked against the actual module interfaces.

Automatic mode offers Standard Mode (default) and Advanced Mode. The selected mode and individual demo timings are recorded in the results. The two strategies are UI choices only until pipeline integration.
