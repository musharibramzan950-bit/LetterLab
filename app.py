"""LetterLab local web app. Run with python app.py."""
import hashlib
import io
import json
import os
import socket
import threading
import webbrowser

# Tiny per-letter matrix products are faster without a large worker pool.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.serving import make_server

from letterlab.recognition import LETTERS, MODEL, REPORT, load_model, predict


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    metrics = json.loads(REPORT.read_text(encoding="utf-8"))
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != metrics["model_sha256"]:
        raise RuntimeError("The saved model and evaluation differ. Run python train.py to rebuild both.")
    weights = load_model()

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'; "
            "style-src 'self' 'unsafe-inline'; form-action 'none'"
        )
        return response

    @app.get("/")
    def playground():
        return render_template("playground.html", page="playground", letters=LETTERS)

    @app.get("/insights")
    def insights():
        return render_template("insights.html", page="insights", stats=metrics, letters=LETTERS)

    @app.get("/api/metrics")
    def results():
        return jsonify(metrics)

    @app.get("/api/health")
    def health():
        return jsonify(ready=True, classes=LETTERS)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Image exceeds the 1 MB upload limit."), 413

    @app.post("/api/predict")
    def recognize():
        if request.mimetype != "image/png":
            return jsonify(error="Send a transparent PNG with the drawing in the alpha channel."), 415
        try:
            with Image.open(io.BytesIO(request.get_data()), formats=["PNG"]) as image:
                if max(image.size) > 1024 or image.mode not in ("RGBA", "LA"):
                    return jsonify(error="Use a transparent PNG up to 1024 × 1024."), 400
                alpha = np.asarray(image.getchannel("A"))
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
            return jsonify(error="Invalid PNG image."), 400
        if alpha.max() < 32 or alpha.min() >= 32:
            return jsonify(error="Draw a letter on a transparent background."), 422
        return jsonify(predict(alpha, weights))

    return app


app = create_app()


def main():
    host = "127.0.0.1"
    port = int(os.environ.get("LETTERLAB_PORT", "5000"))
    # If another local project owns the preferred port, ask Windows for a free one.
    with socket.socket() as probe:
        try:
            probe.bind((host, port))
        except OSError:
            port = 0
    server = make_server(host, port, app, threaded=True)
    url = f"http://{host}:{server.server_port}/"
    print(f"\nLetterLab is ready at {url}\nPress Ctrl+C to stop.\n", flush=True)
    if os.environ.get("LETTERLAB_NO_BROWSER") != "1":
        threading.Timer(0.55, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
