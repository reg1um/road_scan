#!/usr/bin/env python3
"""
Aumovio Perception Pipeline - Real-time ADAS using YOLOv8.

A Minimum Viable Prototype for Advanced Driver Assistance System (ADAS)
perception pipeline that detects vehicles and pedestrians, estimates distance
using the Pinhole Camera Model, and benchmarks system performance.

Author: Aumovio Team
License: MIT
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO  # type: ignore[import-untyped]

# Type alias for OpenCV image frames (using Any to avoid cv2 MatLike issues)
Frame = np.ndarray[Any, Any]


# =============================================================================
# Configuration Constants
# =============================================================================

# ADAS target classes (COCO dataset indices)
ADAS_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    5: "bus",
    7: "truck",
}

# Pinhole Camera Model parameters
FOCAL_LENGTH: float = 500.0  # pixels (calibrated focal length)
REAL_HEIGHTS: dict[str, float] = {
    "person": 1.7,  # meters (average human height)
    "car": 1.5,     # meters (average car height)
    "bus": 3.0,     # meters (average bus height)
    "truck": 3.5,   # meters (average truck height)
}

# Safety thresholds
EMERGENCY_BRAKE_DISTANCE: float = 3.0  # meters
WARNING_DISTANCE: float = 5.0          # meters

# Visualization colors (BGR format)
COLORS: dict[str, tuple[int, int, int]] = {
    "person": (0, 255, 255),    # Yellow
    "car": (0, 255, 0),         # Green
    "bus": (255, 165, 0),       # Orange
    "truck": (255, 0, 255),     # Magenta
    "danger": (0, 0, 255),      # Red
    "warning": (0, 165, 255),   # Orange
    "safe": (0, 255, 0),        # Green
    "dashboard_bg": (40, 40, 40),
    "text": (255, 255, 255),
}


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class Detection:
    """Represents a single detected object with ADAS metadata."""

    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    distance: float  # meters
    is_emergency: bool
    is_warning: bool


@dataclass
class PerformanceMetrics:
    """Tracks real-time performance metrics."""

    inference_time_ms: float
    fps: float
    avg_inference_ms: float
    avg_fps: float


# =============================================================================
# Core Functions
# =============================================================================

def estimate_distance(pixel_height: float, class_name: str) -> float:
    """
    Estimate object distance using the Pinhole Camera Model.

    The formula: d = (f * H) / p
    Where:
        d = distance to object (meters)
        f = focal length (pixels)
        H = real-world height of object (meters)
        p = pixel height of object in image

    Args:
        pixel_height: Height of the detected object in pixels.
        class_name: Type of object for real-world height lookup.

    Returns:
        Estimated distance in meters.
    """
    if pixel_height <= 0:
        return float("inf")

    real_height = REAL_HEIGHTS.get(class_name, 1.5)
    distance = (FOCAL_LENGTH * real_height) / pixel_height
    return round(distance, 2)


def process_detections(results: list) -> list[Detection]:
    """
    Process YOLO results and convert to ADAS detections.

    Args:
        results: Raw YOLO detection results.

    Returns:
        List of Detection objects with distance and safety status.
    """
    detections: list[Detection] = []

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            class_id = int(box.cls[0])

            # Filter for ADAS-relevant classes only
            if class_id not in ADAS_CLASSES:
                continue

            class_name = ADAS_CLASSES[class_id]
            confidence = float(box.conf[0])

            # Extract bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pixel_height = y2 - y1

            # Estimate distance using Pinhole Camera Model
            distance = estimate_distance(pixel_height, class_name)

            # Determine safety status
            is_emergency = distance < EMERGENCY_BRAKE_DISTANCE
            is_warning = EMERGENCY_BRAKE_DISTANCE <= distance < WARNING_DISTANCE

            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    distance=distance,
                    is_emergency=is_emergency,
                    is_warning=is_warning,
                )
            )

    # Sort by distance (closest first) for priority handling
    detections.sort(key=lambda d: d.distance)
    return detections


def draw_detection(
    frame: Frame,
    detection: Detection,
    flash_state: bool,
) -> None:
    """
    Draw bounding box, label, and distance tag for a detection.

    Args:
        frame: OpenCV image frame to draw on.
        detection: Detection object with all metadata.
        flash_state: Current state of flashing animation (for emergencies).
    """
    x1, y1, x2, y2 = detection.bbox

    # Determine color based on safety status
    if detection.is_emergency:
        color = COLORS["danger"] if flash_state else (100, 100, 255)
        thickness = 3
    elif detection.is_warning:
        color = COLORS["warning"]
        thickness = 2
    else:
        color = COLORS.get(detection.class_name, COLORS["safe"])
        thickness = 2

    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Prepare label text
    label = f"{detection.class_name}: {detection.confidence:.0%}"
    distance_tag = f"{detection.distance:.1f}m"

    # Calculate text sizes
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    label_size = cv2.getTextSize(label, font, font_scale, 1)[0]
    dist_size = cv2.getTextSize(distance_tag, font, font_scale, 1)[0]

    # Draw label background
    cv2.rectangle(
        frame,
        (x1, y1 - label_size[1] - 10),
        (x1 + label_size[0] + 5, y1),
        color,
        -1,
    )

    # Draw label text
    cv2.putText(
        frame,
        label,
        (x1 + 2, y1 - 5),
        font,
        font_scale,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    # Draw distance tag at bottom of bounding box
    cv2.rectangle(
        frame,
        (x1, y2),
        (x1 + dist_size[0] + 5, y2 + dist_size[1] + 10),
        color,
        -1,
    )
    cv2.putText(
        frame,
        distance_tag,
        (x1 + 2, y2 + dist_size[1] + 5),
        font,
        font_scale,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def draw_emergency_warning(
    frame: Frame,
    flash_state: bool,
    closest_distance: float,
) -> None:
    """
    Draw flashing emergency brake warning overlay.

    Args:
        frame: OpenCV image frame to draw on.
        flash_state: Current state of flashing animation.
        closest_distance: Distance to the closest detected object.
    """
    if not flash_state:
        return

    height, width = frame.shape[:2]

    # Draw semi-transparent red overlay at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 80), COLORS["danger"], -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Draw warning text
    warning_text = "EMERGENCY BRAKE ACTUATED"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 3

    text_size = cv2.getTextSize(warning_text, font, font_scale, thickness)[0]
    text_x = (width - text_size[0]) // 2
    text_y = 50

    # Draw text with outline for visibility
    cv2.putText(
        frame,
        warning_text,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        warning_text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    # Draw distance indicator
    dist_text = f"OBSTACLE AT {closest_distance:.1f}m"
    dist_size = cv2.getTextSize(dist_text, font, 0.7, 2)[0]
    cv2.putText(
        frame,
        dist_text,
        ((width - dist_size[0]) // 2, 75),
        font,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_dashboard(
    frame: Frame,
    metrics: PerformanceMetrics,
    detection_count: int,
    device: str,
    model_name: str,
) -> None:
    """
    Draw performance dashboard overlay.

    Args:
        frame: OpenCV image frame to draw on.
        metrics: Current performance metrics.
        detection_count: Number of ADAS-relevant detections.
        device: Current compute device (CPU/CUDA).
        model_name: Name of the YOLO model being used.
    """
    height, width = frame.shape[:2]

    # Dashboard dimensions
    dash_width = 280
    dash_height = 140
    dash_x = width - dash_width - 10
    dash_y = 10

    # Draw dashboard background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (dash_x, dash_y),
        (dash_x + dash_width, dash_y + dash_height),
        COLORS["dashboard_bg"],
        -1,
    )
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    # Draw border
    cv2.rectangle(
        frame,
        (dash_x, dash_y),
        (dash_x + dash_width, dash_y + dash_height),
        COLORS["text"],
        1,
    )

    # Dashboard content
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    line_height = 22
    text_x = dash_x + 10
    text_y = dash_y + 25

    # Title
    cv2.putText(
        frame,
        "AUMOVIO PERCEPTION",
        (text_x, text_y),
        font,
        0.6,
        COLORS["text"],
        1,
        cv2.LINE_AA,
    )

    # Performance metrics
    lines = [
        f"Model: {model_name}",
        f"Device: {device.upper()}",
        f"Latency: {metrics.inference_time_ms:.1f}ms (avg: {metrics.avg_inference_ms:.1f}ms)",
        f"FPS: {metrics.fps:.1f} (avg: {metrics.avg_fps:.1f})",
        f"Detections: {detection_count}",
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (text_x, text_y + (i + 1) * line_height),
            font,
            font_scale,
            COLORS["text"],
            1,
            cv2.LINE_AA,
        )


# =============================================================================
# Main Pipeline Class
# =============================================================================

class AumovioPerception:
    """
    Real-time ADAS perception pipeline using YOLOv8.

    Attributes:
        model: Loaded YOLOv8 model instance.
        device: Compute device ('cpu' or 'cuda').
        model_name: Name of the loaded model.
        inference_times: Rolling buffer of inference times for averaging.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "cpu",
        confidence_threshold: float = 0.5,
    ) -> None:
        """
        Initialize the perception pipeline.

        Args:
            model_path: Path to YOLO model weights or model name.
            device: Compute device ('cpu', 'cuda', 'cuda:0', etc.).
            confidence_threshold: Minimum confidence for detections.
        """
        print(f"[INFO] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.device = device
        self.model_name = Path(model_path).stem
        self.confidence_threshold = confidence_threshold

        # Move model to specified device
        self.model.to(device)
        print(f"[INFO] Model loaded on device: {device}")

        # Performance tracking (rolling window of 30 frames)
        self.inference_times: deque[float] = deque(maxlen=30)
        self.frame_times: deque[float] = deque(maxlen=30)
        self.last_frame_time = time.perf_counter()

        # Flash animation state
        self.flash_counter = 0
        self.flash_state = False

    def process_frame(
        self,
        frame: Frame,
    ) -> tuple[Frame, list[Detection], PerformanceMetrics]:
        """
        Process a single frame through the perception pipeline.

        Args:
            frame: Input BGR image frame from OpenCV.

        Returns:
            Tuple of (annotated_frame, detections, performance_metrics).
        """
        # Track frame timing
        current_time = time.perf_counter()
        frame_delta = current_time - self.last_frame_time
        self.last_frame_time = current_time
        self.frame_times.append(frame_delta)

        # Run YOLO inference with timing
        inference_start = time.perf_counter()
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            verbose=False,
        )
        inference_time = (time.perf_counter() - inference_start) * 1000  # ms
        self.inference_times.append(inference_time)

        # Process detections
        detections = process_detections(results)

        # Calculate performance metrics
        avg_inference = sum(self.inference_times) / len(self.inference_times)
        avg_frame_time = sum(self.frame_times) / len(self.frame_times)
        current_fps = 1.0 / frame_delta if frame_delta > 0 else 0.0
        avg_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0

        metrics = PerformanceMetrics(
            inference_time_ms=inference_time,
            fps=current_fps,
            avg_inference_ms=avg_inference,
            avg_fps=avg_fps,
        )

        # Update flash animation (toggle every 5 frames for ~10Hz at 30fps)
        self.flash_counter += 1
        if self.flash_counter >= 5:
            self.flash_counter = 0
            self.flash_state = not self.flash_state

        # Create annotated frame
        annotated_frame = frame.copy()

        # Check for emergency state
        has_emergency = any(d.is_emergency for d in detections)
        closest_distance = detections[0].distance if detections else float("inf")

        # Draw all detections
        for detection in detections:
            draw_detection(annotated_frame, detection, self.flash_state)

        # Draw emergency warning if needed
        if has_emergency:
            draw_emergency_warning(annotated_frame, self.flash_state, closest_distance)

        # Draw performance dashboard
        draw_dashboard(
            annotated_frame,
            metrics,
            len(detections),
            self.device,
            self.model_name,
        )

        return annotated_frame, detections, metrics

    def run_webcam(self, camera_id: int = 0) -> None:
        """
        Run the perception pipeline on webcam feed.

        Args:
            camera_id: OpenCV camera device ID.
        """
        print(f"[INFO] Opening camera {camera_id}...")
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")

        # Set camera resolution (optional, adjust as needed)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("[INFO] Press 'q' to quit, 's' to save screenshot")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[WARN] Failed to read frame")
                    continue

                annotated_frame, detections, metrics = self.process_frame(frame)

                cv2.imshow("Aumovio Perception - ADAS Pipeline", annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    timestamp = int(time.time())
                    filename = f"aumovio_screenshot_{timestamp}.png"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"[INFO] Screenshot saved: {filename}")

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def run_video(self, video_path: str, output_path: str | None = None) -> None:
        """
        Run the perception pipeline on a video file.

        Args:
            video_path: Path to input video file.
            output_path: Optional path to save annotated output video.
        """
        print(f"[INFO] Opening video: {video_path}")
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"[INFO] Video: {width}x{height} @ {fps:.1f}fps, {total_frames} frames")

        # Setup video writer if output path specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[INFO] Output will be saved to: {output_path}")

        print("[INFO] Press 'q' to quit, 'p' to pause/resume")

        frame_count = 0
        paused = False
        annotated_frame: Frame | None = None

        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("[INFO] End of video")
                        break

                    frame_count += 1
                    annotated_frame, detections, metrics = self.process_frame(frame)

                    # Add progress indicator
                    progress = f"Frame: {frame_count}/{total_frames}"
                    cv2.putText(
                        annotated_frame,
                        progress,
                        (10, annotated_frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        COLORS["text"],
                        1,
                        cv2.LINE_AA,
                    )

                    if writer:
                        writer.write(annotated_frame)

                if annotated_frame is not None:
                    cv2.imshow("Aumovio Perception - ADAS Pipeline", annotated_frame)

                # Control playback speed based on original video FPS
                wait_time = max(1, int(1000 / fps))
                key = cv2.waitKey(wait_time) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord("p"):
                    paused = not paused
                    print(f"[INFO] {'Paused' if paused else 'Resumed'}")

        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

            # Print final statistics
            if self.inference_times:
                print("\n" + "=" * 50)
                print("BENCHMARK RESULTS")
                print("=" * 50)
                print(f"Model: {self.model_name}")
                print(f"Device: {self.device.upper()}")
                print(f"Frames Processed: {frame_count}")
                print(f"Average Latency: {sum(self.inference_times) / len(self.inference_times):.2f} ms")
                avg_frame_time = sum(self.frame_times) / len(self.frame_times)
                print(f"Average FPS: {1.0 / avg_frame_time:.2f}")
                print("=" * 50)


# =============================================================================
# CLI Entry Point
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Aumovio Perception - Real-time ADAS using YOLOv8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on webcam (default)
  python aumovio_perception.py

  # Run on webcam with GPU
  python aumovio_perception.py --device cuda

  # Run on video file
  python aumovio_perception.py --video dashcam.mp4

  # Run with larger model and save output
  python aumovio_perception.py --model yolov8s.pt --video input.mp4 --output output.mp4

  # Benchmark comparison
  python aumovio_perception.py --model yolov8n.pt --device cpu --video test.mp4
  python aumovio_perception.py --model yolov8n.pt --device cuda --video test.mp4
        """,
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLO model path or name (default: yolov8n.pt)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "cuda:0", "cuda:1", "mps"],
        help="Compute device (default: cpu)",
    )

    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to input video file (uses webcam if not specified)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save output video (optional)",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID for webcam mode (default: 0)",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Initialize perception pipeline
    pipeline = AumovioPerception(
        model_path=args.model,
        device=args.device,
        confidence_threshold=args.confidence,
    )

    # Run on video or webcam
    if args.video:
        pipeline.run_video(args.video, args.output)
    else:
        pipeline.run_webcam(args.camera)


if __name__ == "__main__":
    main()
