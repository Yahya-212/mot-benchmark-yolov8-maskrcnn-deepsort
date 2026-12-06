# Multi-Object Tracking (MOT) Benchmark: YOLOv8 vs. Mask R-CNN + DeepSORT

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A quantitative **Tracking-by-Detection** benchmark comparing **YOLOv8 + DeepSORT** against **Mask R-CNN (ResNet50-FPN) + DeepSORT** for multi-object tracking, instance segmentation tracking, trajectory motion trails, and object speed estimation.

---

## Architecture

```mermaid
flowchart LR
    A["Input Video Stream"] --> B["Detector / Instance Segmenter\n(YOLOv8 or Mask R-CNN)"]
    B --> C["Kalman Filter\n(8D Kinematic State)"]
    B --> D["Deep Appearance CNN\n(Re-ID Embeddings)"]
    C --> E["Combined Cost Matrix\n(Mahalanobis + Cosine)"]
    D --> E
    E --> F["Hungarian Matching\n& Track Management"]
    F --> G["Annotated Output\n(IDs, Masks, Trails, Speed)"]
```

---

## Benchmark Results (120 Frames)

| Metric | YOLOv8 + DeepSORT | Mask R-CNN + DeepSORT |
| :--- | :---: | :---: |
| **Average FPS** | **20.50 FPS** | 3.90 FPS |
| **Median FPS** | **22.32 FPS** | 4.23 FPS |
| **Detector Latency (avg)** | **23.35 ms** | 207.64 ms |
| **Tracker Latency (avg)** | **185.64 ms** | 226.61 ms |
| **Total Latency (avg)** | **208.99 ms** | 434.26 ms |
| **P95 Total Latency** | **177.15 ms** | 654.57 ms |
| **Avg Detections / Frame** | 6.83 | 10.69 |
| **Avg Active Tracks** | 7.49 | 15.29 |
| **Total Unique Track IDs** | **11** (less fragmentation) | 26 |
| **Peak GPU VRAM** | **372.0 MB** | 870.2 MB |

> **Takeaway:** **YOLOv8 + DeepSORT** achieves **5.25× higher throughput** and uses **2.3× less GPU VRAM**, making it suitable for real-time ADAS and traffic monitoring. **Mask R-CNN + DeepSORT** provides pixel-accurate instance masks and higher recall on crowded scenes at the cost of offline/near-real-time latency.

![Benchmark Comparison](outputs/benchmark_comparison.png)

---

## Repository Structure

```text
mot-benchmark-yolov8-maskrcnn-deepsort/
├── 1_deepsort_yolov8.py             # YOLOv8 + DeepSORT + motion trails & speed estimation
├── 2_deepsort_maskrcnn.py           # Mask R-CNN (ResNet50-FPN) + DeepSORT instance tracking
├── yolov8_deepsort_optimized.py     # GPU-optimized YOLOv8 + DeepSORT pipeline
├── maskrcnn_deepsort_optimized.py   # GPU-optimized Mask R-CNN + DeepSORT pipeline
├── 3_benchmark_comparaison.py       # Side-by-side FPS, latency, VRAM & track stability benchmark
├── 3_evaluation.py                  # Quantitative evaluation utilities
├── outputs/
│   ├── benchmark_comparison.png     # Visual comparison charts
│   └── benchmark_metrics.json       # Raw benchmark metrics
├── videos/                          # Place input test videos here (.mp4/.avi)
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Run YOLOv8 + DeepSORT
python 1_deepsort_yolov8.py

# Run Mask R-CNN + DeepSORT
python 2_deepsort_maskrcnn.py

# Run Full Comparative Benchmark
python 3_benchmark_comparaison.py
```

---

## Author
**Yahya Azough** — Master in Machine Learning & Multimedia Intelligence (MLAIM)
