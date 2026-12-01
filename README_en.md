# ViTai Sensor Viewer

A desktop viewer for ViTai vision-based tactile sensors, built with PyQt6. Supports real-time image preview, force data visualization, and slip detection.

## Features

- Device scanning & auto-discovery (USB)
- Real-time multi-channel image preview (corrected, depth, marker)
- 6-axis force (Fx/Fy/Fz/Mx/My/Mz) real-time plotting
- Slip state detection
- Sensor calibration
- Custom ONNX weight loading (matched by sensor SN)
- Multi-modal data recording (12 types: images / depth / force / slip, saved per episode in segments)
- Cross-platform (Linux / Windows)

## Requirements

- Python 3.10+
- Linux x86_64 or Windows x86_64
- ViTai vision-based tactile sensor hardware

## Quick Start

### Run from Source

```bash
# 1. Install SDK
pip install wheel/pyvitaisdk*-py3-none-linux_x86_64.whl
# Windows:
# pip install wheel/pyvitaisdk*-py3-none-win_amd64.whl

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

### Package

Place exactly one SDK wheel for the current platform in `wheel/`. Supported distribution names: `pyvitaisdk`, `pyvitaisdk4bc`, and `bcvts_gel`. Use `win_amd64` on Windows or `linux_x86_64` on Linux. The selected SDK is bundled in the executable; no external wheel is needed at runtime. Use separate build environments when switching SDKs.

```bash
python build.py
```

Packaged executable will be in the `dist/` directory.

## Usage

![screenshot](1.1.0_image.png)

Follow the numbered buttons on the interface:

**③ Weight Directory (optional)** — Click "Weight Directory" to select a folder containing custom ONNX weight files. The program automatically matches weights to sensor SNs.

```
BC_20260529_mini/
├── WTUVL2141X2600004/
│   ├── WTUVL2141X2600004.onnx.enc
│   └── normalization_params.json
└── WTUVL2141X2600003/
    └── ...
```

**① Connect** — Select a sensor from the SN dropdown and click "Connect". Data collection starts automatically once connected.

**② Start (resume after stop)** — If you pressed "Stop", click "Start" to resume without reconnecting.

## Data Saving

Once inside any sensor category page, the always-visible **Data Capture** panel on the right handles recording and writing data to disk. It works independently of the top **Connect / Start / Stop** buttons.

### How to Record

1. Connect the sensors and start streaming (select SNs at the top → "Connect"). For dexterous hands, optionally click "Import Config [Optional]" first to map fingers to SNs.
2. **Storage** — paste a path into the save-folder field or click "Browse…" to pick a directory.
3. **Save Content** — check the data types to save (`CALIBRATE_IMG` and `WARPED_IMG` are checked by default). "Select All" checks all 12 types.
4. **Task Recording** — click "Start Saving" to record one episode, then "Stop Saving" to finish and flush. Repeated recordings in the same folder are numbered automatically: `episode_0`, `episode_1`, …
5. You can also press `q` / `Esc` to stop. When returning to the home page you will be asked to "Save & Exit" or "Discard & Exit"; discarding deletes the unfinished episode.

Recording is fixed at 30 fps; every 9,000 frames (~5 minutes) a new `segment_XXXXXX.*` is started, with all data types aligned by frame number. `frames_index.csv` records per-frame timestamps for multi-sensor alignment.

### Saved Data Types

| Type | Format | Notes |
|------|--------|-------|
| `CALIBRATE_IMG` | `calibrate.png` | Static calibration image, saved at the sensor folder root |
| `RAW_IMG` / `WARPED_IMG` / `DIFF_IMG` / `MARKER_IMG` | `.mp4` | Images written frame by frame (mp4v codec) |
| `DEPTH_MAP` | `.npy` | Raw float32 depth (incl. baseline) |
| `MARKER_ORIGIN_VECTOR` / `MARKER_CURRENT_VECTOR` / `MARKER_OFFSET_VECTOR` / `XYZ_VECTOR` / `FORCE6D_VECTOR` | `.npy` | Vector data |
| `SLIP_STATE` | `.npy` | 1=CONTACT 2=INCIPIENT_SLIP 3=PARTIAL_SLIP 4=COMPLETE_SLIP 5=NO_OBJ 6=STEADY_HOLD; -1 = unavailable |

### Directory Structure

```text
<save folder>/                       ← folder selected in the panel
└── episode_0/                       ← auto-incremented on each "Start Saving"
    ├── frames_index.csv             ← per-frame timeline: frame, wall_time, <SN>_ms ...
    ├── meta.json                    ← session / sensors / segment manifest
    └── <SN>/                        ← one folder per sensor 
        ├── calibrate.png            ← saved when CALIBRATE_IMG is checked
        ├── warped_img/segment_000000.mp4
        ├── raw_img/segment_000000.mp4
        ├── diff_img/segment_000000.mp4
        ├── marker_img/segment_000000.mp4
        ├── depth_map/segment_000000.npy
        ├── marker_origin_vector/segment_000000.npy
        ├── marker_current_vector/segment_000000.npy
        ├── marker_offset_vector/segment_000000.npy
        ├── xyz_vector/segment_000000.npy
        ├── force6d_vector/segment_000000.npy
        └── slip_state/segment_000000.npy
```

Only checked types produce their corresponding folders / files. Sensors without a force model will not have `force6d_vector/`, and those whose slip detection is unavailable will not have `slip_state/`.

 The dexterous-hand finger↔SN mapping is stored in `capture_client/config/sensor_fingers.json`.

## Project Structure

```
ViTai-Sensor-Desktop/
├── main.py                     # Entry point
├── build.py                    # Select & install SDK, generate build info, run PyInstaller
├── requirements.txt            # Python dependencies (incl. PyInstaller)
├── ViTaiViewer.spec            # Generated PyInstaller spec
├── app/
│   ├── __init__.py
│   ├── styles.qss              # Global stylesheet
│   ├── build_info.py           # Generated version / branch / SDK info
│   ├── sdk.py                  # SDK adapter: pyvitaisdk / bcvts_gel imports
│   ├── main_window.py          # Main window, page navigation & signals
│   ├── sensor_categories.py    # Sensor category definitions
│   ├── sensor_worker.py        # Sensor acquisition thread & force model loading
│   ├── capture_engine.py       # Recording engine: episode segmentation & bilingual text
│   ├── capture_client/         # Recording root (override with VITAI_DATA_DIR)
│   │   ├── data/               # Default recording output when no folder is chosen
│   │   └── config/
│   │       └── sensor_fingers.json # Dexterous-hand finger↔SN mapping
│   └── widgets/
│       ├── __init__.py
│       ├── home_page.py        # Home page: device scan & category selection
│       ├── viewer_page.py      # Viewer page: layout, lifecycle & exit confirmation
│       ├── device_panel.py     # Device control, weight folder & settings
│       ├── capture_config.py   # Data capture panel: storage, type selection, Start/Stop Saving
│       ├── checkable_combo.py  # Multi-select device dropdown
│       ├── multi_sensor_viewer.py # Multi-sensor image layout
│       ├── image_viewer.py     # Single sensor image display
│       ├── data_panel.py       # Force plots & slip status
│       ├── depth_3d_view.py    # 3D depth display
│       └── point_cloud_view.py # Point cloud display
├── wheel/                      # SDK wheels; keep exactly one per build
│                               # pyvitaisdk-*, pyvitaisdk4bc-*, bcvts_gel-*
├── build/                      # PyInstaller intermediates (generated)
├── dist/                       # Packaging output (generated)
│   ├── ViTaiViewer.exe         # Windows executable; Linux outputs ViTaiViewer
│   └── settings.json           # Generated at runtime; stores the weight folder
├── README.md                   # Chinese documentation
├── README_en.md                # English documentation
└── 1.1.0_image.png             # Screenshot
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Sensor not detected | Verify USB connection, click "Refresh" |
| Choppy video | Default display rate is 30fps, adjust `display_freq` in `main_window.py` |
| Build error `appdirs` | Already handled; ensure `build.py` includes `--hidden-import appdirs` |
| NumPy version conflict after packaging | Ensure numpy < 2.0; pyvitaisdk depends on `numpy<=1.26.4` |

## License

Internal use.
