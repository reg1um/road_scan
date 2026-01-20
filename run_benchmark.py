#!/usr/bin/env python3
"""
Automated benchmark script for Aumovio Perception pipeline.
Runs headless benchmarks and outputs results in a structured format.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from ultralytics import YOLO  # type: ignore[import-untyped]


@dataclass
class BenchmarkResult:
    model: str
    device: str
    avg_latency_ms: float
    avg_fps: float
    min_latency_ms: float
    max_latency_ms: float
    std_latency_ms: float
    frames_processed: int


@dataclass
class SystemInfo:
    cpu: str
    gpu: str
    ram_gb: float
    os: str
    python: str
    torch_version: str
    cuda_available: bool
    cuda_version: str | None


def get_system_info() -> SystemInfo:
    """Collect system specifications."""
    # CPU info
    try:
        with open("/proc/cpuinfo") as f:
            cpu_info = f.read()
        cpu = ""
        for line in cpu_info.split("\n"):
            if "model name" in line:
                cpu = line.split(":")[1].strip()
                break
    except Exception:
        cpu = platform.processor() or "Unknown"

    # RAM info
    ram_gb = 0.0
    try:
        with open("/proc/meminfo") as f:
            mem_info = f.read()
        for line in mem_info.split("\n"):
            if "MemTotal" in line:
                ram_kb = int(line.split()[1])
                ram_gb = round(ram_kb / 1024 / 1024, 1)
                break
    except Exception:
        pass

    # GPU info
    gpu = "N/A"
    cuda_version = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda

    return SystemInfo(
        cpu=cpu,
        gpu=gpu,
        ram_gb=ram_gb,
        os=f"{platform.system()} {platform.release()}",
        python=platform.python_version(),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_version=cuda_version,
    )


def run_benchmark(
    model_path: str,
    device: str,
    num_frames: int = 100,
    warmup_frames: int = 10,
    input_size: tuple[int, int] = (640, 480),
) -> BenchmarkResult:
    """Run inference benchmark on synthetic frames."""
    print(f"  Loading {model_path} on {device}...")
    model = YOLO(model_path)
    model.to(device)

    # Generate synthetic frames (random noise simulating camera input)
    frames = [
        np.random.randint(0, 255, (*input_size, 3), dtype=np.uint8)
        for _ in range(num_frames + warmup_frames)
    ]

    # Warmup
    print(f"  Warming up ({warmup_frames} frames)...")
    for i in range(warmup_frames):
        _ = model(frames[i], verbose=False)

    # Benchmark
    print(f"  Benchmarking ({num_frames} frames)...")
    latencies = []

    for i in range(num_frames):
        start = time.perf_counter()
        _ = model(frames[warmup_frames + i], verbose=False)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed)

    latencies_arr = np.array(latencies)

    return BenchmarkResult(
        model=model_path,
        device=device,
        avg_latency_ms=round(float(np.mean(latencies_arr)), 2),
        avg_fps=round(1000.0 / float(np.mean(latencies_arr)), 2),
        min_latency_ms=round(float(np.min(latencies_arr)), 2),
        max_latency_ms=round(float(np.max(latencies_arr)), 2),
        std_latency_ms=round(float(np.std(latencies_arr)), 2),
        frames_processed=num_frames,
    )


def main() -> None:
    print("=" * 60)
    print("AUMOVIO PERCEPTION - AUTOMATED BENCHMARK")
    print("=" * 60)

    # Collect system info
    print("\n[1/3] Collecting system information...")
    sys_info = get_system_info()
    print(f"  CPU: {sys_info.cpu}")
    print(f"  GPU: {sys_info.gpu}")
    print(f"  RAM: {sys_info.ram_gb} GB")
    print(f"  CUDA: {sys_info.cuda_available} ({sys_info.cuda_version})")

    # Define benchmark configurations
    models = ["yolov8n.pt", "yolov8s.pt"]
    devices = ["cpu"]
    if sys_info.cuda_available:
        devices.append("cuda")

    # Run benchmarks
    print("\n[2/3] Running benchmarks...")
    results: list[BenchmarkResult] = []

    for model in models:
        for device in devices:
            print(f"\n  Benchmark: {model} @ {device}")
            try:
                result = run_benchmark(model, device, num_frames=50)
                results.append(result)
                print(f"    -> {result.avg_fps:.1f} FPS, {result.avg_latency_ms:.1f}ms latency")
            except Exception as e:
                print(f"    -> FAILED: {e}")

    # Output results
    print("\n[3/3] Results summary...")
    output = {
        "system": asdict(sys_info),
        "benchmarks": [asdict(r) for r in results],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Save to JSON
    with open("benchmark_data.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"{'Model':<15} {'Device':<8} {'Latency (ms)':<15} {'FPS':<10}")
    print("-" * 60)
    for r in results:
        print(f"{r.model:<15} {r.device:<8} {r.avg_latency_ms:<15.2f} {r.avg_fps:<10.2f}")
    print("=" * 60)
    print(f"\nResults saved to benchmark_data.json")


if __name__ == "__main__":
    main()
