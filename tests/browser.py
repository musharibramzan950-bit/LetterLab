"""Run the browser integration suite with the system browser, without WebDriver."""
import argparse
from pathlib import Path
from threading import Event, Thread
import webbrowser

from flask import request, send_from_directory
from werkzeug.serving import make_server

from app import create_app

HERE = Path(__file__).resolve().parent


def run(open_browser=True):
    app = create_app()
    finished = Event()
    outcome = {}

    @app.get("/checks")
    def page():
        return send_from_directory(HERE, "browser.html")

    @app.get("/checks.js")
    def javascript():
        return send_from_directory(HERE, "browser.js")

    @app.post("/result")
    def result():
        outcome.update(request.get_json())
        finished.set()
        return "", 204

    server = make_server("127.0.0.1", 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/checks"
    Thread(target=server.serve_forever, daemon=True).start()
    print("Browser checks at", url, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        if not finished.wait(timeout=150):
            raise SystemExit("Timed out waiting for the browser test page.")
        print(outcome["message"])
        if not outcome["passed"]:
            raise SystemExit(1)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", action="store_true", help="Print test URL without opening it")
    run(not parser.parse_args().manual)
