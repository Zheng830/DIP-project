from flask import Flask, render_template, request, jsonify
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import cv2
from modules.video_processing import process_video

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024


def encode_image(image):
    scale = min(1, 1000 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Image encoding failed.')
    return 'data:image/png;base64,' + base64.b64encode(data).decode()


@app.get('/')
def index():
    return render_template('index.html')


@app.post('/api/video')
def video():
    file = request.files.get('video')
    mode = request.form.get('mode', 'standard')
    if not file or mode not in ('standard', 'advanced'):
        return jsonify(error='Select a video and a valid mode.'), 400
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ('.mp4', '.mov', '.avi', '.mkv', '.webm'):
        return jsonify(error='Unsupported video format.'), 400
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / ('video' + suffix)
            file.save(path)
            return jsonify(process_video(path, mode, encode_image))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception('Video processing failed')
        return jsonify(error='Processing failed. See server terminal.'), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, threaded=True)
