# Aumovio Perception - Real-time ADAS Pipeline

A Minimum Viable Prototype for an Advanced Driver Assistance System (ADAS) perception pipeline using YOLOv8. Detects vehicles and pedestrians, estimates distance using the Pinhole Camera Model, and provides real-time performance benchmarking.

## Features

- **Object Detection**: YOLOv8-based detection for `person`, `car`, `bus`, `truck`
- **Distance Estimation**: Monocular depth estimation using the Pinhole Camera Model
- **Safety Alerts**: Flashing emergency brake warning when objects are < 3 meters away
- **Performance Dashboard**: Real-time FPS and inference latency display
- **Flexible Input**: Supports webcam, video files, and output recording
- **Hardware Options**: CPU, CUDA (NVIDIA GPU), and MPS (Apple Silicon) support

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/road_scan.git
cd road_scan

# Install dependencies (using uv - recommended)
uv sync

# Or using pip
pip install -e .
```

### Dependencies

- Python 3.10+
- OpenCV (with GUI support)
- Ultralytics (YOLOv8)
- NumPy

## Usage

### Basic Usage (Webcam)

```bash
python aumovio_perception.py
```

### Video File Input

```bash
python aumovio_perception.py --video dashcam.mp4
```

### GPU Acceleration

```bash
# NVIDIA GPU
python aumovio_perception.py --device cuda

# Apple Silicon
python aumovio_perception.py --device mps
```

### Save Output Video

```bash
python aumovio_perception.py --video input.mp4 --output output.mp4
```

### Full Options

```bash
python aumovio_perception.py --help

Options:
  --model       YOLO model (default: yolov8n.pt)
  --device      cpu, cuda, cuda:0, mps (default: cpu)
  --video       Input video path (uses webcam if not set)
  --output      Output video path (optional)
  --camera      Camera device ID (default: 0)
  --confidence  Detection threshold (default: 0.5)
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save screenshot (webcam mode) |
| `p` | Pause/Resume (video mode) |

## How It Works

### Distance Estimation (Pinhole Camera Model)

The system estimates distance using monocular vision:

```
d = (f × H) / p
```

Where:
- `d` = distance to object (meters)
- `f` = focal length (500 pixels, calibrated)
- `H` = real-world object height (1.5m for cars, 1.7m for people)
- `p` = object height in pixels (from bounding box)

### Safety Zones

| Distance | Status | Visual |
|----------|--------|--------|
| < 3m | Emergency | Flashing red warning |
| 3-5m | Warning | Orange bounding box |
| > 5m | Safe | Green bounding box |

## Benchmarking

Compare performance across different configurations:

```bash
# CPU vs GPU
python aumovio_perception.py --model yolov8n.pt --device cpu --video test.mp4
python aumovio_perception.py --model yolov8n.pt --device cuda --video test.mp4

# Model comparison
python aumovio_perception.py --model yolov8n.pt --device cuda --video test.mp4
python aumovio_perception.py --model yolov8s.pt --device cuda --video test.mp4
```

Results are displayed in the on-screen dashboard and printed at the end of video processing. Record your findings in `BENCHMARK_RESULTS.md`.

### Model Options

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| yolov8n.pt | 6 MB | Fastest | Good |
| yolov8s.pt | 22 MB | Fast | Better |
| yolov8m.pt | 52 MB | Medium | Best |

## Project Structure

```
road_scan/
├── aumovio_perception.py   # Main ADAS pipeline
├── pyproject.toml          # Project dependencies
├── BENCHMARK_RESULTS.md    # Performance tracking
├── AGENTS.md               # AI coding guidelines
└── README.md
```

## Test Data Sources

For realistic testing, download dashcam footage:

- [KITTI Dataset](http://www.cvlibs.net/datasets/kitti/) - Automotive benchmark
- YouTube dashcam videos (search "dashcam drive Frankfurt" or similar)

## Limitations

- Distance estimation is approximate (single camera)
- Requires camera calibration for accurate measurements
- Performance depends on hardware capabilities

For production ADAS, consider:
- Stereo cameras or LiDAR fusion
- Proper camera calibration
- TensorRT optimization for deployment

## License

MIT
