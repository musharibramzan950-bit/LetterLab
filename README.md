# LetterLab – Handwritten Alphabet Recognition System

Draw an uppercase letter with a mouse, stylus or finger. LetterLab shows the **28 × 28 image** the model sees, ranks **all 26 letters** and updates its prediction after each stroke. Everything runs locally after setup.

The scikit-learn neural network recognized **30,557 of 31,346** held-out uppercase EMNIST images correctly, for **97.48% test accuracy**.

[Quick start](#run-on-windows) · [Screenshots](#screenshots) · [Test results](#measured-performance) · [Model card](docs/model-card.md) · [Reproduce the results](#reproduce-the-results)

![LetterLab playground with a live prediction for a drawn A](docs/playground.jpg)

## Run on Windows

Clone the repository or extract the ZIP. Open the folder containing **app.py**. Use 64-bit Python 3.14 with the `python` command available. Double-click **run.bat** for automatic setup and launch, or open Command Prompt in that folder and run the following commands.

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The first installation needs internet access to obtain Python packages. The application, tests and training work offline after installation. The model, data, icons and font are included. There is no frontend build step.

Your browser opens automatically. The server listens only on 127.0.0.1 and uses port 5000 when available. If another program uses it, LetterLab picks a free port and prints the URL. Press **Ctrl+C** in the server terminal to stop. Subsequent launches can use `run.bat` or `.venv\Scripts\python.exe app.py`.

To use PowerShell without activating scripts, invoke `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe app.py` after creating the environment. Open the LetterLab folder itself in VS Code to use its included interpreter and test settings. If you previously selected a different interpreter for this folder, choose **Python → Select Interpreter** and select `.venv\Scripts\python.exe`.

## Explore the app

- Start drawing to replace the initial A. Draw one uppercase letter at a time. Try a medium stroke with space around the edges. The model updates after a short pause between strokes.
- Use **Undo** or **Ctrl+Z** to reverse a stroke, sample selection or clear operation. Change ink color or stroke size and try the light and dark themes.
- Select any A–Z sample. Every sample is a hand-authored pen path rendered into the same canvas as a user drawing. The prediction endpoint receives only a transparent PNG.
- Select **View all 26** to sort by probability or alphabet. Hover over a row for a more precise score. Percentages are rounded independently.
- Open **Model Insights** to explore test results, validation history and the most common errors. Choose a matrix cell with a click or arrow keys, or export raw counts as a CSV.

## Screenshots

The dark playground shows a sample U and its processed pixels. Open **View all 26** to compare the complete ranking. Select either image to enlarge it.

| Dark mode | All 26 predictions |
| --- | --- |
| [![Teal U on the drawing pad, with 99.7% confidence and a pixel preview](docs/playground-dark.jpg)](docs/playground-dark.jpg) | [![Probability chart with U ranked first and V second](docs/probabilities.jpg)](docs/probabilities.jpg) |

### Would you read this as U or V?

This is the actual model input for one held-out image. Make a guess before revealing the result.

![An ambiguous handwritten letter from the EMNIST test set, enlarged from 28 by 28 pixels](docs/letter-challenge.svg)

<details>
<summary>Reveal the dataset label and the model's answer</summary>

EMNIST labels this image **U**. LetterLab chose **V** with a score of **51.90%**, followed by **U** at **48.01%**. The remaining probability is spread across the other letters.

To reproduce this example, use zero-based row `8566` in `data/test.npz`. Its source index in the original EMNIST ByClass test split is `31938`.

```python
import numpy as np
from letterlab.recognition import LETTERS, load_model, predict

with np.load("data/test.npz") as data:
    row = 8566
    print("Label", LETTERS[data["labels"][row]])
    result = predict(data["images"][row], load_model())
    for letter in ("V", "U"):
        print(letter, format(result["probabilities"][letter], ".2%"))
```

</details>

## Measured performance

| Split or metric | Bundled run |
| --- | ---: |
| Original training images | 61,994 |
| Extra augmented training views | 61,994 |
| Validation images | 5,391 |
| Official uppercase test images | 31,346 |
| Correct test predictions | 30,557 |
| Top-1 test accuracy | 97.48% |
| Mean recall across letters | 97.27% |

The reported accuracy measures scanned handwriting from EMNIST. Freehand accuracy depends on writing style and device. The network always chooses among A–Z for a nonempty drawing, so a symbol or incomplete letter can receive a confident answer.

**The most common mistake was U → V.** The model read 80 of 2,002 true U examples as V. The selected cell below shows this error in context. Each row represents the actual letter and each column represents a prediction.

[![Model Insights showing the official test metrics, the U-to-V confusion matrix cell and the validation curve](docs/insights.jpg)](docs/insights.jpg)

[Model and dataset notes](docs/model-card.md) · [Raw counts and training history](model/metrics.json)

## Reproduce the results

Use the activated environment in the project root.

| Command | Purpose |
| --- | --- |
| `python -m unittest discover -v` | Run API, preprocessing, sample, data and artifact checks. |
| `python -m tests.browser` | Open an isolated local browser test page, run all samples and interaction checks, then exit the test server. |
| `python train.py --verify` | Recompute predictions on every test image and compare all 676 matrix entries with the saved report. |
| `python train.py` | Fit and calibrate a new model for 18 epochs from the bundled data, replacing both model files. |

Stop the running app before retraining and restart it afterward. Training is CPU-only. Seeds are fixed, though numerical libraries and hardware can affect results. The browser tests use synthetic touch and pen events and need a modern browser. Use `python -m tests.browser --manual` to choose the browser yourself.

## Project layout

| Path | Contents |
| --- | --- |
| `app.py`, `run.bat` | Flask routes, local HTTP server, browser launch and Windows setup |
| `letterlab/recognition.py` | Shared normalization, features, scoring and pixel preview |
| `train.py`, `prepare_data.py` | Offline training and optional reconstruction of the data subset |
| `data/` | Compressed, upright EMNIST train and test images with labels and source indices |
| `model/` | NumPy weights and a JSON evaluation report with file checksums |
| `templates/`, `static/` | Pages, inline SVG icons, local font, drawing paths, CSS and JavaScript |
| `tests/`, `docs/` | Automated checks, screenshots and model card |

## Local API

- `GET /api/health` returns model readiness and supported classes.
- `POST /api/predict` accepts a raw `image/png` body with ink in the alpha channel. Use a transparent background, at most 1024 × 1024 pixels and 1 MiB. The JSON response includes `letter`, `confidence` in [0,1], `probabilities` keyed by letter, and `pixels` in [0,255].
- `GET /api/metrics` returns the saved training history, evaluation metrics, model information and confusion matrix.

Set `LETTERLAB_PORT` to choose a preferred port or `LETTERLAB_NO_BROWSER=1` to suppress automatic browser launch. The local app does not save drawings. Only the theme preference is stored in the browser.

## Credits

The images come from [EMNIST ByClass, distributed by NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). Please cite Gregory Cohen, Saeed Afshar, Jonathan Tapson and André van Schaik, [EMNIST, an extension of MNIST to handwritten letters](https://arxiv.org/abs/1702.05373), 2017. DM Sans is distributed under the [SIL Open Font License](static/fonts/OFL.txt).
