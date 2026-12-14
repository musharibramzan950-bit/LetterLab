# LetterLab model card

## Intended use

LetterLab classifies one uppercase English letter from a transparent drawing surface. It is designed for local classroom demonstrations and experimentation. The system has no rejection class, word segmentation or language model. It cannot verify authorship.

## Data and separation

The source is the [NIST EMNIST ByClass binary archive](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip). The ByClass mapping assigns 10 through 35 to A through Z. We retain those labels, subtract 10, and transpose the two image axes to recover upright letters. Every archive contains three aligned arrays.

| Array | Shape | Meaning |
| --- | --- | --- |
| images | N × 28 × 28 | Unsigned 8-bit grayscale, white ink on black |
| labels | N | Unsigned 8-bit class index, A = 0 and Z = 25 |
| indices | N | Zero-based row in the corresponding original IDX split |

The official training file supplies up to 2,600 examples per class sampled without replacement with NumPy seed 2817. G contributes 2,517 images and K contributes 2,468. The resulting 67,385 originals are split by class using stratified random sampling with seed 42. Validation receives 5,391 of these. Augmentation happens only after splitting. The separate official test file contributes every one of its 31,346 uppercase images, with natural class frequencies.

Training and evaluation need only the bundled NPZ files. For provenance, `python prepare_data.py path\to\gzip.zip` can recreate the two data files from an existing original NIST archive. This optional command overwrites the bundled data files. Retrain afterward to refresh the stored file hashes.

## Pipeline

1. Threshold the alpha mask at 32 to locate the bounding box. Crop and scale the longest side to 22 pixels, keeping the aspect ratio with a two-pixel minimum. Center the result on a 28 × 28 tile.
2. Estimate relative stroke width from the increase in ink after a 3 × 3 maximum filter. Blend in a limited amount of expansion for thin strokes. The UI displays this exact tile.
3. For training only, create one additional view per original with mild affine changes and a random change in ink thickness. Use 123,988 total views per epoch.
4. Pool unsigned image gradients into eight soft orientation bins over a 7 × 7 grid. Normalize these 392 edge features locally. Append 196 weighted average grayscale values from a 14 × 14 image.
5. Train a scikit-learn MLP with 588 inputs, 160 ReLU units and 26 output logits. Use Adam, learning rate 0.002, batch size 384 and L2 penalty 0.025. The dense layers contain 98,426 trainable parameters.
6. Select the highest validation accuracy over 18 epochs. Fit a single temperature by minimizing validation negative log likelihood. At inference, divide logits by that temperature before softmax. This changes reported confidence while preserving the ranking.
7. Save just the numeric arrays and calibration scalar. NumPy and SciPy evaluate the network locally. No pickle or model download is required.

## Evaluation and limitations

The selected checkpoint was epoch 18, with 97.22% validation accuracy and a fitted temperature of approximately 1.047. Of 31,346 test images, 30,557 were classified correctly and 789 were misclassified. Top-1 accuracy was 97.4829%. Macro recall, which gives every letter equal weight, was 97.2745%.

| Actual | Predicted | Count |
| --- | --- | ---: |
| U | V | 80 |
| O | D | 40 |
| D | O | 34 |
| I | J | 17 |

The [evaluation report](../model/metrics.json) stores raw counts with true labels on rows, predicted labels on columns, both in A–Z order. Accuracy is the trace divided by the total. The UI uses a nonlinear color scale to make low-frequency mistakes visible. Its cell readouts and CSV use the actual counts.

The evaluation measures the official dataset split. It does not establish accuracy on a particular touchscreen, writing style or population. The 26 demonstration drawings are interface tests and are excluded from the training, calibration and reported test score. Out-of-scope inputs, such as digits and disconnected marks, may be scored with high confidence.

## Reference

G. Cohen, S. Afshar, J. Tapson and A. van Schaik (2017), [EMNIST, an extension of MNIST to handwritten letters](https://arxiv.org/abs/1702.05373). [Dataset description and official distribution](https://www.nist.gov/itl/products-and-services/emnist-dataset).
