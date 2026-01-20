# Aumovio Perception - Benchmark Results

> Last updated: 2026-01-20 18:53:58

## System Specifications

| Component | Specification |
|-----------|---------------|
| CPU | AMD Ryzen 7 5800H with Radeon Graphics |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU |
| RAM | 31.2 GB |
| OS | Linux 6.12.66-1-lts |
| Python | 3.11.0 |
| PyTorch | 2.9.0+cu128 |
| CUDA | 12.8 |

## Benchmark Results

### YOLOv8 Model Comparison

| Model | Device | Avg Latency (ms) | Avg FPS | Min Latency | Max Latency | Std Dev |
|-------|--------|------------------|---------|-------------|-------------|---------|
| yolov8n.pt | CPU | 30.23 | 33.08 | 27.12 | 36.30 | 2.51 |
| yolov8n.pt | CUDA | 5.67 | **176.37** | 5.20 | 6.30 | 0.29 |
| yolov8s.pt | CPU | 64.91 | 15.41 | 61.45 | 68.18 | 1.43 |
| yolov8s.pt | CUDA | 5.86 | **170.50** | 5.39 | 6.76 | 0.31 |

### Key Findings

1. **GPU Acceleration**: CUDA provides ~5.3x speedup for YOLOv8n (176 vs 33 FPS)
2. **Model Trade-off**: YOLOv8s is 2.1x slower than YOLOv8n on CPU, but nearly identical on GPU
3. **Real-time Capable**: Both models exceed 30 FPS on GPU, suitable for real-time ADAS
4. **CPU Viability**: YOLOv8n achieves 33 FPS on CPU - viable for systems without GPU

### Performance Analysis

```
GPU Speedup (YOLOv8n): 176.37 / 33.08 = 5.33x faster
GPU Speedup (YOLOv8s): 170.50 / 15.41 = 11.07x faster

Model Size Impact (CPU):  64.91 / 30.23 = 2.15x slower for larger model
Model Size Impact (CUDA): 5.86 / 5.67  = 1.03x slower (negligible)
```

### Recommendations

| Use Case | Recommended Config | Expected FPS |
|----------|-------------------|--------------|
| Real-time ADAS (GPU) | yolov8n.pt + CUDA | ~176 FPS |
| Real-time ADAS (CPU) | yolov8n.pt + CPU | ~33 FPS |
| High Accuracy (GPU) | yolov8s.pt + CUDA | ~170 FPS |
| Offline Analysis | yolov8s.pt + CPU | ~15 FPS |

## Benchmark Methodology

- **Test Type**: Synthetic frames (640x480 random noise)
- **Warmup Frames**: 10 (excluded from results)
- **Benchmark Frames**: 50
- **Measurement**: End-to-end inference time including pre/post processing

## How to Reproduce

```bash
# Run automated benchmark
python run_benchmark.py

# Or manual testing with video
python aumovio_perception.py --model yolov8n.pt --device cuda --video test.mp4
```

## Future Optimizations

- [ ] TensorRT optimization for NVIDIA GPUs (potential 2x speedup)
- [ ] ONNX export for cross-platform deployment
- [ ] INT8 quantization for edge devices
- [ ] Test with yolov8m.pt for accuracy comparison
- [ ] Benchmark on actual dashcam footage (KITTI dataset)
