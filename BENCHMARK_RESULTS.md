# Aumovio Perception - Benchmark Results

## System Specifications

| Component | Specification |
|-----------|---------------|
| CPU | [Your CPU Model] |
| GPU | [Your GPU Model / N/A] |
| RAM | [Amount] GB |
| OS | [Operating System] |
| Python | 3.11+ |

## Benchmark Results

### YOLOv8 Model Comparison

| Model | Hardware | Resolution | Avg Latency (ms) | Avg FPS | Notes |
|-------|----------|------------|------------------|---------|-------|
| yolov8n.pt | CPU | 1280x720 | - | - | Nano model (fastest) |
| yolov8n.pt | CUDA | 1280x720 | - | - | GPU acceleration |
| yolov8s.pt | CPU | 1280x720 | - | - | Small model |
| yolov8s.pt | CUDA | 1280x720 | - | - | Better accuracy |
| yolov8m.pt | CUDA | 1280x720 | - | - | Medium model |

### Test Dataset

| Source | Duration | Resolution | Description |
|--------|----------|------------|-------------|
| Dashcam Frankfurt | 30s | 1920x1080 | Urban driving scenario |
| KITTI Dataset | - | 1242x375 | Automotive benchmark |
| Webcam | Live | 1280x720 | Real-time testing |

## How to Reproduce

```bash
# CPU Benchmark
python aumovio_perception.py --model yolov8n.pt --device cpu --video test_video.mp4

# GPU Benchmark (NVIDIA CUDA)
python aumovio_perception.py --model yolov8n.pt --device cuda --video test_video.mp4

# Compare models
python aumovio_perception.py --model yolov8s.pt --device cuda --video test_video.mp4
```

## Performance Notes

1. **YOLOv8n (Nano)**: Best for real-time applications where FPS > 30 is required
2. **YOLOv8s (Small)**: Good balance of speed and accuracy
3. **YOLOv8m (Medium)**: Better accuracy, suitable for non-real-time analysis

## Distance Estimation Accuracy

The Pinhole Camera Model provides approximate distance estimates. For production ADAS:
- Consider stereo camera or LiDAR fusion
- Calibrate focal length for your specific camera
- Account for road inclination and vehicle pitch

## Future Optimizations

- [ ] TensorRT optimization for NVIDIA GPUs
- [ ] ONNX export for cross-platform deployment
- [ ] INT8 quantization for edge devices
- [ ] Multi-threading for video decoding
