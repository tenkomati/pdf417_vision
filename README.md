# pdf417-vision

`pdf417-vision` is a Python package focused on the part that usually fails first in real-world PDF417 workflows:

- find the barcode inside a larger image
- rectify the region
- preprocess it into decoder-friendly variants

The package is designed to hand the result off to an external decoder such as [`sparkfish/pdf417decoder`](https://github.com/sparkfish/pdf417decoder/tree/dev/python).

## Goals

- Accept `numpy.ndarray`, OpenCV images, Pillow images, and `.jpg` / `.png` paths
- Detect PDF417 regions in hard document photos and screenshots
- Return a rectified crop plus preprocessed variants ready for another decoder
- Keep the detection and preprocessing pipeline under our control

## Installation

```bash
pip install -e .[dev]
```

## Quickstart

```python
from pdf417_vision import detect, detect_and_prepare, detect_prepare_and_decode, read_text

candidates = detect("sample.png")
result = detect_and_prepare("sample.png")

prepared = result.prepared
sparkfish_input = prepared.primary

prepared_result, decode_result = detect_prepare_and_decode("sample.png")
if decode_result and decode_result.success:
    print(decode_result.text)
    print(decode_result.variant_name)

text = read_text("sample.png")
print(text)

fast_text = read_text("sample.png", mode="fast")
print(fast_text)

auto_text = read_text("sample.png", mode="auto")
print(auto_text)
```

`detect_prepare_and_decode()` tries:

- the rectified crop pipeline
- additional grayscale and binary variants
- wider bbox crops around the detected region

This is useful because some real images decode better with a slightly wider crop than with the fully rectified candidate.

You can choose between:

- `mode="auto"`: tries `fast` first and falls back to `robust` only if needed
- `mode="robust"`: tries the full variant set
- `mode="fast"`: tries the shortlist of variants that performed best in our real samples

## Jupyter Notebook

Minimal usage in an `ipynb`:

```python
from pdf417_vision import read_text

text = read_text("/Users/matiassanchez/Downloads/dnibel (1).jpg")
print(text)

text_fast = read_text("/Users/matiassanchez/Downloads/dnibel (1).jpg", mode="fast")
print(text_fast)

text_auto = read_text("/Users/matiassanchez/Downloads/dnibel (1).jpg", mode="auto")
print(text_auto)
```

If you want debug information too:

```python
from pdf417_vision import detect_prepare_and_decode

prepared_result, decode_result = detect_prepare_and_decode(
    "/Users/matiassanchez/Downloads/dnibel (1).jpg"
)

print(decode_result.text)
print(decode_result.variant_name)
print(prepared_result.candidate.bbox)
```

For a full visual debug report inside a notebook:

```python
from pdf417_vision import inspect_pipeline, display_debug_report

report = inspect_pipeline("/Users/matiassanchez/Downloads/dnibel (1).jpg")
display_debug_report(report, max_candidates=2, max_panels_per_candidate=12)
```

There is also a helper script:

```bash
python scripts/debug_pdf417.py "/Users/matiassanchez/Downloads/dnibel (1).jpg" --mode auto
```

If you want inline figures from that script or from `display_debug_report()`, install `matplotlib`.
```

## What `detect_and_prepare()` returns

The best candidate plus:

- `rectified`: rectified grayscale crop of the barcode region
- `grayscale`: trimmed and scaled grayscale version
- `primary`: enhanced grayscale image intended as the default input for an external decoder
- `variants`: alternative preprocessing outputs you can try if the decoder is sensitive to thresholding

## Example with `sparkfish/pdf417decoder`

According to the project README, `sparkfish/pdf417decoder` can decode from a `PIL.Image` object. This package exposes helpers for that flow:

```python
from pdf417_vision import detect_prepare_and_decode

prepared_result, decode_result = detect_prepare_and_decode("sample.png")
if decode_result and decode_result.success:
    print(decode_result.text)
```

Current variants:

- `gray`
- `enhanced`
- `artifact_cleaned`
- `artifact_cleaned_otsu`
- `binary_otsu`
- `binary_adaptive`

`artifact_cleaned` is intended for cases where the barcode has dark stains or marks on top of it. It tries to preserve narrow vertical bar structures and turn other dark blobs back to white.

## Current preprocessing flow

For the best detected candidate, the package currently:

1. rectifies the barcode region from the original image
2. rotates it if needed to keep the barcode horizontal
3. trims empty margins around dark barcode content
4. upscales short crops to a decoder-friendly height
5. applies CLAHE, denoising, and light sharpening
6. emits grayscale and binary variants

## Package layout

- `src/pdf417_vision/io.py`: input normalization
- `src/pdf417_vision/detectors/classical.py`: classical detector
- `src/pdf417_vision/preprocess.py`: crop cleanup and preprocessing
- `src/pdf417_vision/pipeline.py`: public orchestration API

## Notes on decoding

The in-repo experimental decoder is no longer the primary path for this project. The intended workflow is:

1. use `pdf417-vision` to localize and prepare the barcode
2. pass `prepared.primary` or one of the binary variants to `sparkfish/pdf417decoder`

## Next milestones

1. benchmark preprocessing variants against `sparkfish/pdf417decoder`
2. add heuristics specialized for tiny screenshots and low-height crops
3. add optional export helpers for writing prepared candidates to disk
