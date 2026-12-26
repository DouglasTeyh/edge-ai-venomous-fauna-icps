# Raspberry Pi 5 — NCNN & Hybrid MOG2 Benchmark Results

Measured on **Raspberry Pi 5** (`aarch64`, Debian Bookworm, kernel `6.12.87+rpt-rpi-2712`) using **NCNN** (`ncnn 1.0.20261020`, `ultralytics 8.4.262`, `torch 2.16.0+cpu`).

> **Power / Thermal Constraint:** Run under a `< 5A` USB-C power supply (`throttled=0x50000` past undervoltage flag, no active throttling), capped at **`1.5 GHz`** (`scaling_max_freq=1500000`) and **`2 CPU cores`** (`taskset -c 0,1`, `OMP_NUM_THREADS=2`) to avoid 5V rail sag. Full 2.4 GHz / 4-core official 27W PSU results will be even faster.

## NCNN Inference Summary (1280×720 input, 20 measured frames + 3 warmup)

| Model | `imgsz` | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) | FPS | RAM Mean (MB) | Max Temp (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n_416_ncnn_model` | 416 | 44.52 | 10.14 | 36.79 | 60.37 | 36.42 | 62.18 | **22.46** | 325.4 | 45.0 |
| `yolov8n_640_ncnn_model` | 640 | 101.80 | 10.16 | 103.73 | 115.52 | 86.83 | 117.64 | **9.82** | 346.9 | 45.5 |
| `yolo11n_416_ncnn_model` | 416 | 44.80 | 10.22 | 37.39 | 58.83 | 37.18 | 59.03 | **22.32** | 347.4 | 46.1 |
| `yolo11n_640_ncnn_model` | 640 | 103.88 | 6.97 | 107.19 | 107.62 | 89.91 | 108.95 | **9.63** | 347.4 | 48.8 |
| `yolo26n_416_ncnn_model` | 416 | 42.33 | 9.72 | 35.88 | 57.19 | 35.65 | 57.22 | **23.62** | 347.4 | 46.6 |
| `yolo26n_640_ncnn_model` | 640 | 100.26 | 9.81 | 103.87 | 109.77 | 86.23 | 109.95 | **9.97** | 347.4 | 48.3 |

## Files

- `rpi5_ncnn_benchmark_summary.csv`: Aggregated latency, FPS, RAM, and thermal metrics per model.
- `rpi5_ncnn_benchmark_per_frame.csv`: Per-frame inference latency, RSS RAM, and CPU temperature.
- `rpi5_hybrid_benchmark.csv`: Hybrid MOG2 motion-triggered + idle-scan pipeline (`yolo26n_416_ncnn_model`, 80 synthetic 1280×720 frames).
- `rpi5_env.json`: Hardware, kernel, CPU frequency, and library versions.
- `run_full_rpi5_benchmark.py`: Reproducible benchmark script.
