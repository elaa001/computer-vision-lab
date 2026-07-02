# Computer Vision Lab

A collection of classical computer vision projects built with OpenCV — no deep learning, just careful use of thresholding, morphology, contour analysis, Hough transforms, and watershed segmentation.

| Project | Description |
|---|---|
| [Coin Detection](#1-coin-detection--currency-counter) | Watershed-based coin counter with live calibration, supports TL/USD/EUR |
| [Cell Classification](#2-cell-classification-alyuvar--akyuvar-detection) | Detects and counts red (Alyuvar) and white (Akyuvar) blood cells in microscope images |
| [Vehicle Tracking](#3-vehicle-tracking--counting) | Detects, tracks, and counts cars/motorcycles crossing a line in highway footage |

## Repository Structure

```
computer-vision-lab/
├── README.md
├── coin-detection/
│   ├── detector.py
│   ├── detector_v2.py
│   └── samples/output.png
├── cell-classification/
│   ├── detector.py
│   └── samples/output.png
└── vehicle-tracking/
    ├── tracker.py
    └── samples/output.png
```

## Tech Stack

- Python
- OpenCV (`cv2`)
- NumPy
- Standard library (`json`, `math`, `tkinter` where applicable)

```bash
pip install opencv-python numpy
```

---

## 1. Coin Detection & Currency Counter

An interactive OpenCV tool that detects coins in an image, separates touching/overlapping coins using watershed segmentation, classifies each coin by radius into a currency denomination, and totals the amount — all tunable live through an on-screen control panel. Supports Turkish Lira, US Dollar, and Euro coin sets.

![Coin detection sample](coin-detection/samples/output.png)

**Files:** `coin-detection/detector.py` (main), `coin-detection/detector_v2.py` (alternate/updated version)

### Features

- **Live control panel** with trackbars for every processing parameter — blur, morphology, foreground threshold, minimum area, and per-tier radius boundaries — so detection can be calibrated visually without touching code
- **Watershed segmentation** to separate coins that are touching or overlapping, using a distance-transform-based foreground/background split
- **Multi-currency support**: switch between TL (Kuruş/Lira), USD (Cents/Dollar), and EUR (Cents/Euro) denomination tiers with one trackbar
- **Radius-based denomination classification**: each detected coin is matched to the closest configured radius tier to determine its value
- **Per-image calibration persistence**: settings are saved to a sidecar `.json` file next to each image, so recalibrating one image never affects another, and reopening an image auto-restores its last settings
- **File picker integration**: press `A` to browse and add new coin images at runtime via a Tkinter file dialog, no restart required
- **Live dashboard bar** showing total coin count and total monetary value, updated in real time as parameters change

### How It Works

1. The image is converted to grayscale and median-blurred to reduce noise.
2. Otsu's threshold (optionally inverted) separates coins from the background.
3. A morphological **closing** operation fills small holes inside coin regions.
4. **Sure background** is obtained by dilating the filled mask; **sure foreground** is obtained by thresholding a distance transform (pixels far from any edge = definitely inside a coin).
5. The unknown region (background minus foreground) is marked, and `cv2.watershed` splits touching coins along their boundaries.
6. For each resulting region, a minimum enclosing circle is fit, and its radius is compared against the active currency's tier boundaries to assign a denomination.
7. Detected coins are outlined and labeled, and the total value/coin count is rendered in a footer bar.

### How to Run

```bash
cd coin-detection
python detector.py
```

| Key | Action |
|-----|--------|
| `A` | Open a file browser to add a new coin image |
| `S` | Save the current trackbar settings for the active image |
| `Q` / `Esc` | Exit |

Use the **Select Image** trackbar to switch between loaded images, and the **Currency Mode** trackbar to switch between TL / USD / EUR denomination tiers. Adjust the radius tier trackbars (`R_Tier 1`–`R_Tier 6`) so each coin size in your image maps to the correct denomination.

### Known Limitations

- Classification is radius-only — coins of different denominations but similar physical size can be confused.
- Watershed quality depends heavily on lighting/contrast; heavily shadowed or low-contrast images may need more aggressive blur/morphology tuning.
- Per-image JSON calibration means new images always start from default trackbar values until manually tuned and saved.

---

## 2. Cell Classification (Alyuvar / Akyuvar Detection)

A classical computer vision pipeline that detects and counts red blood cells (**Alyuvar**) and white blood cells (**Akyuvar**) in a microscope image, combining contour analysis and Hough Circle detection, with overlap suppression to avoid double-counting.

![Cell classification sample](cell-classification/samples/output.png)

**Files:** `cell-classification/detector.py`

### Features

- **White blood cell (Akyuvar) detection** via thresholding + contour analysis, tuned for the larger, irregularly-shaped, darker-stained nuclei
- **Red blood cell (Alyuvar) detection** via `HoughCircles`, tuned for small, round, uniformly-shaped cells
- **Overlap suppression**: red blood cell candidates that fall inside or too close to a detected white blood cell are discarded, preventing a WBC from being double-counted as an RBC
- **Color/saturation filtering**: RBC candidates are checked against local HSV statistics to reject dark or over-saturated regions (likely WBC pixels or debris)
- **Reading-order numbering**: detections are sorted top-to-bottom, left-to-right before labeling, so IDs increase in a natural scanning order
- **Annotated output** with distinct colors and labels for each cell type, plus per-cell ID numbers

### How It Works

1. **Akyuvar (WBC) pass**: The image is grayscaled, median-blurred, and inverse-thresholded to isolate dark nuclei regions. Contours above an area threshold are treated as white blood cells, circled, and stored for use in the next pass.
2. **Alyuvar (RBC) pass**: `HoughCircles` is run on a separately blurred grayscale image to find small, round cell candidates.
3. Each RBC candidate is checked against distance to known WBCs (skipped if overlapping) and local HSV stats (skipped if too saturated or too dark).
4. Surviving detections are annotated on the output image with circles, labels, and sequential IDs.

### How to Run

```bash
cd cell-classification
python detector.py
```

Place your microscope image in this folder as `cells.png` (or update the filename in the script). Two windows will open — the original image and the annotated result. Press any key to close.

### Known Limitations

- Detection thresholds (blur size, `HoughCircles` parameters, area cutoffs) are tuned for a specific image scale/staining and may need recalibration for other datasets.
- No confidence scoring — every candidate that passes the filters is counted as a positive detection.
- Overlapping/clustered red blood cells can be under-counted since Hough circle fitting struggles with heavily touching cells.

---

## 3. Vehicle Tracking & Counting

A real-time vehicle detection, tracking, and counting system for highway footage. Classifies vehicles as **cars** or **motorcycles** by contour size, tracks them frame-to-frame with a lightweight centroid tracker, and counts them as they cross a virtual line — with results logged to JSON.

![Vehicle tracking sample](vehicle-tracking/samples/output.png)

**Files:** `vehicle-tracking/tracker.py`

### Features

- **Background subtraction** with `MOG2` (shadow detection disabled) to isolate moving objects from static highway scenery
- **Region of interest (ROI) masking** to ignore the smoky/hazy right-hand area and the top horizon, reducing false positives
- **Morphological cleanup** (`OPEN` + `CLOSE`) to remove noise and fill gaps in vehicle blobs
- **Size-based classification**: contour area determines whether a detection is a `Moto` or `Car`
- **Centroid-distance tracking**: matches detections across frames using nearest-centroid association within a search radius, with a grace period to survive brief occlusion
- **Line-crossing counter**: counts a vehicle exactly once when its centroid crosses a horizontal reference line, in either direction
- **Live HUD overlay** showing running car/motorcycle counts
- **JSON export** with per-vehicle crossing events (ID, timestamp, frame number, position) plus a summary total

### How It Works

1. Each frame is resized and masked to the region of interest.
2. `MOG2` background subtraction produces a foreground mask, cleaned up with morphological operations.
3. Contours above an area threshold are treated as vehicle detections and classified by size.
4. Detections are matched to existing tracks by nearest centroid (within a 60px radius); unmatched detections spawn new track IDs.
5. Tracks that disappear are kept alive for up to 8 frames before being dropped, to avoid ID churn from momentary detection loss.
6. When a track's centroid crosses the reference line, it's counted once and logged.
7. On exit, the full event log and summary counts are written to `vehicle_counts.json`.

### How to Run

```bash
cd vehicle-tracking
python tracker.py
```

Place your video file in this folder and update the filename in the script (default: `highway.mp4`). Press `q` to stop and save results.

Output (`vehicle_counts.json`):

```json
{
  "cars": [ { "id": 20, "time_seconds": 12.4, "frame": 372, "position": {"x": 210, "y": 450} } ],
  "motorcycles": [ ... ],
  "summary": { "cars": 2, "motorcycles": 9 }
}
```

### Known Limitations

- Classification is purely area-based (no shape/aspect-ratio checks), so distant or partially occluded cars can occasionally be misclassified as motorcycles.
- Background subtraction is sensitive to lighting/weather changes (fog, smoke) — the ROI mask mitigates but doesn't eliminate this.
- No re-identification after a vehicle leaves the frame and re-enters; tracking is strictly frame-to-frame.

---

## License

MIT — feel free to use and adapt any of these projects.